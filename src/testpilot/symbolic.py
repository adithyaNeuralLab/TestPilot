"""AI-free symbolic execution, constraint solver, domain partitioning, and assertion inference."""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .models import EdgeCase, FunctionInfo, ParameterInfo


@dataclass
class DecisionLeaf:
    """A single root-to-leaf path in a function's AST decision tree."""

    path_id: str
    constraints: List[Tuple[ast.AST, bool]]  # (condition_ast, expected_truth)
    return_node: Optional[ast.AST] = None
    raise_exc: Optional[str] = None
    line_number: int = 0


def _flatten_conjunctions(cond: ast.AST, truth: bool) -> List[Tuple[ast.AST, bool]]:
    """Decompose ``and`` (when True) or ``or`` (when False) via De Morgan's laws."""
    if isinstance(cond, ast.UnaryOp) and isinstance(cond.op, ast.Not):
        return _flatten_conjunctions(cond.operand, not truth)
    if isinstance(cond, ast.BoolOp):
        if truth and isinstance(cond.op, ast.And):
            items: List[Tuple[ast.AST, bool]] = []
            for v in cond.values:
                items.extend(_flatten_conjunctions(v, True))
            return items
        if (not truth) and isinstance(cond.op, ast.Or):
            items = []
            for v in cond.values:
                items.extend(_flatten_conjunctions(v, False))
            return items
        if truth and isinstance(cond.op, ast.Or):
            # Pick first satisfiable disjunct as primary path constraint
            return _flatten_conjunctions(cond.values[0], True)
        if (not truth) and isinstance(cond.op, ast.And):
            return _flatten_conjunctions(cond.values[0], False)
    return [(cond, truth)]


def extract_decision_tree(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    max_paths: int = 24,
) -> List[DecisionLeaf]:
    """Extract root-to-leaf symbolic decision paths from *func_node*."""
    leaves: List[DecisionLeaf] = []

    def walk_stmts(
        stmts: List[ast.stmt],
        constraints: List[Tuple[ast.AST, bool]],
        idx: int = 0,
    ) -> None:
        if len(leaves) >= max_paths:
            return
        if idx >= len(stmts):
            leaves.append(
                DecisionLeaf(
                    path_id=f"P{len(leaves) + 1}",
                    constraints=list(constraints),
                    line_number=stmts[-1].lineno if stmts else func_node.lineno,
                )
            )
            return

        stmt = stmts[idx]
        if isinstance(stmt, ast.Return):
            leaves.append(
                DecisionLeaf(
                    path_id=f"P{len(leaves) + 1}",
                    constraints=list(constraints),
                    return_node=stmt.value,
                    line_number=stmt.lineno,
                )
            )
            return
        if isinstance(stmt, ast.Raise):
            exc = (
                ast.unparse(stmt.exc.func)
                if isinstance(stmt.exc, ast.Call)
                else (ast.unparse(stmt.exc) if stmt.exc else "Exception")
            )
            leaves.append(
                DecisionLeaf(
                    path_id=f"P{len(leaves) + 1}",
                    constraints=list(constraints),
                    raise_exc=exc,
                    line_number=stmt.lineno,
                )
            )
            return
        if isinstance(stmt, ast.If):
            t_constraints = constraints + _flatten_conjunctions(stmt.test, True)
            f_constraints = constraints + _flatten_conjunctions(stmt.test, False)
            # True branch
            if stmt.body:
                walk_stmts(stmt.body, t_constraints, 0)
            else:
                walk_stmts(stmts, t_constraints, idx + 1)
            # False / elif / else branch
            if stmt.orelse:
                walk_stmts(stmt.orelse, f_constraints, 0)
            else:
                walk_stmts(stmts, f_constraints, idx + 1)
            return

        walk_stmts(stmts, constraints, idx + 1)

    walk_stmts(func_node.body, [], 0)
    return leaves


@dataclass
class _DomainState:
    """Constraint state for a single parameter."""

    low: float = -math.inf
    low_inc: bool = False
    high: float = math.inf
    high_inc: bool = False
    excluded_nums: Set[float] = field(default_factory=set)
    exact_val: Any = None
    has_exact: bool = False
    must_be_none: Optional[bool] = None
    is_bool: Optional[bool] = None
    is_float: bool = False
    str_eq: Optional[str] = None
    str_neq: Set[str] = field(default_factory=set)
    str_prefix: Optional[str] = None
    str_suffix: Optional[str] = None
    str_contains: Optional[str] = None
    min_len: int = 0
    max_len: Optional[int] = None
    is_collection: bool = False
    is_str: bool = False


def _invert_cmp(op: ast.cmpop) -> ast.cmpop:
    mapping = {
        ast.Lt: ast.GtE(),
        ast.LtE: ast.Gt(),
        ast.Gt: ast.LtE(),
        ast.GtE: ast.Lt(),
        ast.Eq: ast.NotEq(),
        ast.NotEq: ast.Eq(),
        ast.Is: ast.IsNot(),
        ast.IsNot: ast.Is(),
        ast.In: ast.NotIn(),
        ast.NotIn: ast.In(),
    }
    return mapping.get(type(op), op)


def _flip_dir_cmp(op: ast.cmpop) -> ast.cmpop:
    mapping = {
        ast.Lt: ast.Gt(),
        ast.LtE: ast.GtE(),
        ast.Gt: ast.Lt(),
        ast.GtE: ast.LtE(),
        ast.Eq: ast.Eq(),
        ast.NotEq: ast.NotEq(),
    }
    return mapping.get(type(op), op)


def solve_constraints(
    constraints: List[Tuple[ast.AST, bool]],
    params: List[ParameterInfo],
    base_defaults: Dict[str, str],
) -> Optional[Dict[str, str]]:
    """Pure-Python constraint solver for AST path conditions.

    Returns a concrete ``{param_name: python_literal_expr}`` dict if satisfiable,
    or ``None`` if the path constraints are contradictory (UNSAT).
    """
    states: Dict[str, _DomainState] = {}
    param_map = {p.name: p for p in params if p.kind not in {"vararg", "kwarg"}}
    for p in param_map.values():
        ann = (p.annotation or "").lower()
        st = _DomainState(
            is_float=("float" in ann) or any(t == "float" for t in p.inferred_types),
            is_str=("str" in ann) or any(t == "str" for t in p.inferred_types),
            is_collection=any(t in ann for t in ("list", "dict", "set", "tuple"))
            or any(t.startswith("list") or t in {"dict", "set", "tuple"} for t in p.inferred_types),
        )
        states[p.name] = st

    for cond_node, truth in constraints:
        if isinstance(cond_node, ast.Compare):
            left = cond_node.left
            for op, right in zip(cond_node.ops, cond_node.comparators):
                effective_op = op if truth else _invert_cmp(op)

                # Handle len(param) <op> int
                if (
                    isinstance(left, ast.Call)
                    and isinstance(left.func, ast.Name)
                    and left.func.id == "len"
                    and left.args
                    and isinstance(left.args[0], ast.Name)
                    and left.args[0].id in states
                    and isinstance(right, ast.Constant)
                    and isinstance(right.value, int)
                ):
                    st = states[left.args[0].id]
                    val = right.value
                    if isinstance(effective_op, ast.Eq):
                        st.min_len = max(st.min_len, val)
                        st.max_len = val if st.max_len is None else min(st.max_len, val)
                    elif isinstance(effective_op, ast.Gt):
                        st.min_len = max(st.min_len, val + 1)
                    elif isinstance(effective_op, ast.GtE):
                        st.min_len = max(st.min_len, val)
                    elif isinstance(effective_op, ast.Lt):
                        st.max_len = (val - 1) if st.max_len is None else min(st.max_len, val - 1)
                    elif isinstance(effective_op, ast.LtE):
                        st.max_len = val if st.max_len is None else min(st.max_len, val)
                    elif isinstance(effective_op, ast.NotEq) and val == 0:
                        st.min_len = max(st.min_len, 1)
                    left = right
                    continue

                # Normalize constant <op> param -> param <flipped_op> constant
                pname: Optional[str] = None
                cnode: Optional[ast.AST] = None
                if isinstance(left, ast.Name) and left.id in states:
                    pname, cnode = left.id, right
                elif isinstance(right, ast.Name) and right.id in states:
                    pname, cnode = right.id, left
                    effective_op = _flip_dir_cmp(effective_op)

                if pname and isinstance(cnode, ast.Constant):
                    st = states[pname]
                    val = cnode.value
                    if val is None:
                        if isinstance(effective_op, (ast.Is, ast.Eq)):
                            if st.must_be_none is False:
                                return None
                            st.must_be_none = True
                        elif isinstance(effective_op, (ast.IsNot, ast.NotEq)):
                            if st.must_be_none is True:
                                return None
                            st.must_be_none = False
                    elif isinstance(val, bool):
                        if isinstance(effective_op, (ast.Is, ast.Eq)):
                            st.is_bool = val
                        elif isinstance(effective_op, (ast.IsNot, ast.NotEq)):
                            st.is_bool = not val
                    elif isinstance(val, (int, float)):
                        st.must_be_none = False
                        if isinstance(val, float):
                            st.is_float = True
                        if isinstance(effective_op, ast.Gt):
                            if val >= st.low:
                                st.low, st.low_inc = float(val), False
                        elif isinstance(effective_op, ast.GtE):
                            if val > st.low:
                                st.low, st.low_inc = float(val), True
                        elif isinstance(effective_op, ast.Lt):
                            if val <= st.high:
                                st.high, st.high_inc = float(val), False
                        elif isinstance(effective_op, ast.LtE):
                            if val < st.high:
                                st.high, st.high_inc = float(val), True
                        elif isinstance(effective_op, ast.Eq):
                            if st.has_exact and st.exact_val != val:
                                return None
                            st.has_exact, st.exact_val = True, val
                            st.low = st.high = float(val)
                            st.low_inc = st.high_inc = True
                        elif isinstance(effective_op, ast.NotEq):
                            st.excluded_nums.add(float(val))
                    elif isinstance(val, str):
                        st.must_be_none = False
                        st.is_str = True
                        if isinstance(effective_op, ast.Eq):
                            if st.str_eq is not None and st.str_eq != val:
                                return None
                            st.str_eq = val
                        elif isinstance(effective_op, ast.NotEq):
                            st.str_neq.add(val)
                        elif isinstance(effective_op, ast.In):
                            st.str_contains = val

                # Membership: param in (1, 2, 3) / ['a', 'b']
                elif (
                    isinstance(left, ast.Name)
                    and left.id in states
                    and isinstance(right, (ast.List, ast.Tuple, ast.Set))
                    and right.elts
                    and isinstance(effective_op, ast.In)
                ):
                    first = right.elts[0]
                    if isinstance(first, ast.Constant):
                        st = states[left.id]
                        st.has_exact = True
                        st.exact_val = first.value
                left = right

        elif isinstance(cond_node, ast.Name) and cond_node.id in states:
            st = states[cond_node.id]
            if truth:
                st.must_be_none = False
                if st.is_str:
                    st.min_len = max(st.min_len, 1)
                elif st.is_collection:
                    st.min_len = max(st.min_len, 1)
                elif not st.is_float:
                    st.is_bool = True if "bool" in (param_map[cond_node.id].annotation or "").lower() else None
            else:
                if st.is_str:
                    st.str_eq = ""
                elif st.is_collection:
                    st.max_len = 0
                elif "bool" in (param_map[cond_node.id].annotation or "").lower():
                    st.is_bool = False
                else:
                    st.must_be_none = True

        elif isinstance(cond_node, ast.Call) and isinstance(cond_node.func, ast.Attribute):
            if isinstance(cond_node.func.value, ast.Name) and cond_node.func.value.id in states:
                st = states[cond_node.func.value.id]
                if truth and cond_node.args and isinstance(cond_node.args[0], ast.Constant):
                    arg_val = cond_node.args[0].value
                    if isinstance(arg_val, str):
                        st.is_str = True
                        if cond_node.func.attr == "startswith":
                            st.str_prefix = arg_val
                        elif cond_node.func.attr == "endswith":
                            st.str_suffix = arg_val

    # Materialize concrete values per parameter
    result = dict(base_defaults)
    for pname, st in states.items():
        if st.must_be_none is True:
            result[pname] = "None"
            continue
        if st.is_bool is not None:
            result[pname] = repr(st.is_bool)
            continue
        if st.max_len is not None and st.min_len > st.max_len:
            return None

        # Numeric resolution
        if st.has_exact or st.low > -math.inf or st.high < math.inf or st.excluded_nums:
            if st.low > st.high or (st.low == st.high and not (st.low_inc and st.high_inc)):
                return None
            if st.has_exact:
                val = float(st.exact_val)
                if val in st.excluded_nums:
                    return None
                if val < st.low or (val == st.low and not st.low_inc):
                    return None
                if val > st.high or (val == st.high and not st.high_inc):
                    return None
                result[pname] = repr(st.exact_val if st.is_float or isinstance(st.exact_val, float) else int(val))
                continue

            step = 0.5 if st.is_float else 1
            candidate: Optional[float] = None
            if st.low > -math.inf and st.high < math.inf:
                mid = (st.low + st.high) / 2.0
                c = mid if st.is_float else float(int(round(mid)))
                if not st.is_float and st.low + 1 < st.high:
                    c = float(int(math.floor(st.low) + 1))
                if (c > st.low or (c == st.low and st.low_inc)) and (c < st.high or (c == st.high and st.high_inc)) and c not in st.excluded_nums:
                    candidate = c
                else:
                    # Scan small range
                    cur = st.low if st.low_inc else st.low + step
                    while cur <= st.high and len(st.excluded_nums) + 10 > 0:
                        if (cur > st.low or st.low_inc) and (cur < st.high or st.high_inc) and cur not in st.excluded_nums:
                            candidate = cur
                            break
                        cur += step
                        if cur - st.low > 1000:
                            break
            elif st.low > -math.inf:
                candidate = st.low if st.low_inc else (st.low + step)
                while candidate in st.excluded_nums:
                    candidate += step
            elif st.high < math.inf:
                candidate = st.high if st.high_inc else (st.high - step)
                while candidate in st.excluded_nums:
                    candidate -= step
            else:
                candidate = 1.0 if st.is_float else 1
                while candidate in st.excluded_nums:
                    candidate += step

            if candidate is None:
                return None
            result[pname] = repr(float(candidate) if st.is_float else int(candidate))
            continue

        # String resolution
        if st.str_eq is not None:
            if st.str_eq in st.str_neq:
                return None
            result[pname] = repr(st.str_eq)
            continue
        if st.is_str or st.str_prefix or st.str_suffix or st.str_contains:
            s_val = f"{st.str_prefix or ''}{st.str_contains or 'sample'}{st.str_suffix or ''}"
            while len(s_val) < st.min_len:
                s_val += "x"
            if st.max_len is not None and len(s_val) > st.max_len:
                s_val = s_val[: st.max_len]
            if s_val in st.str_neq:
                s_val = s_val + "_alt" if (st.max_len is None or len(s_val) < st.max_len) else "z"
            result[pname] = repr(s_val)
            continue

        # Collection length resolution
        if st.is_collection:
            target_len = max(st.min_len, 0 if st.max_len == 0 else min(2, st.max_len or 2))
            ann_low = (param_map[pname].annotation or "").lower()
            if ann_low.startswith("dict"):
                items = ", ".join(f"'k{i}': {i}" for i in range(target_len))
                result[pname] = "{" + items + "}"
            elif ann_low.startswith("set"):
                result[pname] = "set()" if target_len == 0 else "{" + ", ".join(str(i + 1) for i in range(target_len)) + "}"
            elif ann_low.startswith("tuple"):
                if target_len == 0:
                    result[pname] = "()"
                elif target_len == 1:
                    result[pname] = "(1,)"
                else:
                    result[pname] = "(" + ", ".join(str(i + 1) for i in range(target_len)) + ")"
            else:
                result[pname] = "[" + ", ".join(str(i + 1) for i in range(target_len)) + "]"

    return result


def partition_input_domains(fn: FunctionInfo) -> List[EdgeCase]:
    """Generate equivalence-class input domain partitions for *fn*."""
    from .edge_cases import default_value_for_param

    base = {
        p.name: default_value_for_param(p)
        for p in fn.parameters
        if p.kind not in {"vararg", "kwarg"}
    }
    cases: List[EdgeCase] = []
    for p in fn.parameters:
        if p.kind in {"vararg", "kwarg"}:
            continue
        ann = (p.annotation or "").lower()
        if "int" in ann or "int" in p.inferred_types:
            for label, val in (("negative_domain", "-10"), ("zero_domain", "0"), ("positive_domain", "42")):
                args = dict(base)
                args[p.name] = val
                cases.append(
                    EdgeCase(
                        category="domain_partition",
                        description=f"Equivalence class {label} for '{p.name}'",
                        param_name=p.name,
                        sample_args=args,
                        rationale=f"Input domain partition ({label})",
                        line_number=fn.start_line,
                        source="symbolic",
                    )
                )
        elif "str" in ann or "str" in p.inferred_types:
            for label, val in (("empty_str", "''"), ("ascii_str", "'alpha_123'"), ("long_str", repr("x" * 64))):
                args = dict(base)
                args[p.name] = val
                cases.append(
                    EdgeCase(
                        category="domain_partition",
                        description=f"Equivalence class {label} for '{p.name}'",
                        param_name=p.name,
                        sample_args=args,
                        rationale=f"Input domain partition ({label})",
                        line_number=fn.start_line,
                        source="symbolic",
                    )
                )
    return cases


def infer_return_assertion(
    return_node: Optional[ast.AST],
    sample_args: Dict[str, str],
) -> Optional[str]:
    """Infer a concrete expected return Python expression from *return_node* and *sample_args*."""
    if return_node is None:
        return None
    if isinstance(return_node, ast.Constant):
        return repr(return_node.value)

    # Try evaluating pure arithmetic / string / builtin expression on concrete args
    safe_builtins = {
        "len": len,
        "abs": abs,
        "min": min,
        "max": max,
        "sum": sum,
        "round": round,
        "sorted": sorted,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "list": list,
        "tuple": tuple,
        "set": set,
        "dict": dict,
    }
    try:
        env: Dict[str, Any] = {}
        for k, v_expr in sample_args.items():
            env[k] = eval(v_expr, {"__builtins__": safe_builtins}, {})
        code = compile(ast.Expression(body=return_node), "<symbolic>", "eval")
        val = eval(code, {"__builtins__": safe_builtins}, env)
        if isinstance(val, (int, float, str, bool, type(None), list, dict, tuple, set)):
            return repr(val)
    except Exception:
        return None
    return None


def generate_symbolic_cases(
    fn: FunctionInfo,
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    base_defaults: Dict[str, str],
) -> List[EdgeCase]:
    """Run decision-tree symbolic analysis + constraint solving on *func_node*."""
    leaves = extract_decision_tree(func_node)
    results: List[EdgeCase] = []
    seen_args: Set[Tuple[Tuple[str, str], ...]] = set()

    for leaf in leaves:
        solved = solve_constraints(leaf.constraints, fn.parameters, base_defaults)
        if solved is None:
            continue
        key = tuple(sorted(solved.items()))
        if key in seen_args:
            continue
        seen_args.add(key)

        expected_ret = infer_return_assertion(leaf.return_node, solved) if not leaf.raise_exc else None
        cond_summary = " and ".join(
            f"{'not ' if not t else ''}({ast.unparse(c)})" for c, t in leaf.constraints
        ) or "unconditional path"
        results.append(
            EdgeCase(
                category="symbolic_path",
                description=f"Symbolic path {leaf.path_id}: {cond_summary[:70]}",
                sample_args=solved,
                expected_exception=leaf.raise_exc,
                expected_return_expr=expected_ret,
                rationale=f"Solved decision-tree constraints at L{leaf.line_number}: {cond_summary}",
                line_number=leaf.line_number,
                source="symbolic",
            )
        )

    return results
