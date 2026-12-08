"""Offline property-based testing and seeded fuzz testing engines."""

from __future__ import annotations

import importlib
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .models import (
    FunctionInfo,
    FuzzFailure,
    FuzzReport,
    ModuleInfo,
    ParameterInfo,
    PropertyTestOutcome,
)


def _fuzz_value_for_param(param: ParameterInfo, rng: random.Random, *, aggressive: bool = False) -> Any:
    ann = (param.annotation or "").replace("typing.", "").lower()
    inferred = [t.lower() for t in param.inferred_types]

    if "bool" in ann or "bool" in inferred:
        return rng.choice([True, False])
    if "int" in ann or "int" in inferred:
        pool = [-10**6, -1, 0, 1, 2, 10, 100, 10**6]
        if aggressive:
            pool.extend([None, "", 0.0])  # type: ignore[list-item]
        return rng.choice(pool + [rng.randint(-500, 500)])
    if "float" in ann or "float" in inferred:
        pool = [-1e6, -1.5, -0.0, 0.0, 0.5, 1.0, 1e6, float("inf"), float("-inf"), float("nan")]
        return rng.choice(pool + [rng.uniform(-100.0, 100.0)])
    if "str" in ann or "str" in inferred:
        unicode_samples = [
            "",
            "   ",
            "\x00",
            "\n\t\r",
            "café_🚀",
            "مرحبا",
            "../../etc/passwd",
            "'; DROP TABLE t; --",
            "a" * 512,
            "normal_text",
        ]
        if aggressive:
            unicode_samples.append("".join(chr(rng.randint(32, 126)) for _ in range(rng.randint(0, 40))))
        return rng.choice(unicode_samples)
    if ann.startswith("list") or "list" in inferred:
        choice = rng.randint(0, 4)
        if choice == 0:
            return []
        if choice == 1:
            return [rng.randint(-10, 10)]
        if choice == 2:
            return [rng.randint(-50, 50) for _ in range(rng.randint(2, 10))]
        if choice == 3 and aggressive:
            cir: List[Any] = [1]
            cir.append(cir)
            return cir
        return [0, 0, -1, 1]
    if ann.startswith("dict") or "dict" in inferred:
        choice = rng.randint(0, 3)
        if choice == 0:
            return {}
        if choice == 1:
            return {"k": rng.randint(0, 10)}
        if choice == 2 and aggressive:
            cd: Dict[str, Any] = {"a": 1}
            cd["self"] = cd
            return cd
        return {"nested": {"x": [1, 2]}}

    return rng.choice([None, 0, 1, -1, "", "sample", [], [1], {}])


def _resolve_callable(fn: FunctionInfo, project_root: Path) -> Optional[Callable[..., Any]]:
    src_dir = project_root / "src"
    added: List[str] = []
    for d in (str(src_dir), str(project_root)):
        if Path(d).exists() and d not in sys.path:
            sys.path.insert(0, d)
            added.append(d)
    try:
        mod = importlib.import_module(fn.module_name)
        target = getattr(mod, fn.name, None)
        return target if callable(target) else None
    except Exception:
        return None
    finally:
        for d in added:
            if d in sys.path:
                sys.path.remove(d)


def fuzz_project(
    project_root: Path | str,
    modules: List[ModuleInfo],
    *,
    trials_per_function: int = 25,
    seed: int = 42,
    aggressive: bool = False,
    expected_exceptions: tuple[type[BaseException], ...] = (ValueError, TypeError),
) -> FuzzReport:
    """Run seeded offline fuzzing on top-level synchronous functions."""
    root = Path(project_root).resolve()
    rng = random.Random(seed)
    failures: List[FuzzFailure] = []
    fuzzed = 0
    total_trials = 0

    for mod in modules:
        for fn in mod.functions:
            if fn.is_async or fn.is_private or not fn.parameters:
                continue
            target = _resolve_callable(fn, root)
            if target is None:
                continue
            fuzzed += 1
            for t_idx in range(trials_per_function):
                total_trials += 1
                trial_seed = rng.randint(0, 10_000_000)
                trial_rng = random.Random(trial_seed)
                kwargs = {
                    p.name: _fuzz_value_for_param(p, trial_rng, aggressive=aggressive)
                    for p in fn.parameters
                    if p.kind not in {"vararg", "kwarg"}
                }
                try:
                    target(**kwargs)
                except expected_exceptions:
                    continue
                except Exception as exc:
                    failures.append(
                        FuzzFailure(
                            function_name=f"{mod.module_name}.{fn.qualname}",
                            seed=trial_seed,
                            trial=t_idx + 1,
                            kwargs_repr={k: repr(v)[:120] for k, v in kwargs.items()},
                            exception_type=type(exc).__name__,
                            message=str(exc)[:200],
                        )
                    )
                    break  # Move to next function after recording failure

    return FuzzReport(
        functions_fuzzed=fuzzed,
        total_trials=total_trials,
        failures=failures,
        seed=seed,
    )


def run_property_tests(
    project_root: Path | str,
    modules: List[ModuleInfo],
    *,
    trials: int = 20,
    seed: int = 123,
) -> List[PropertyTestOutcome]:
    """Automatically derive and test algebraic/structural properties for functions."""
    root = Path(project_root).resolve()
    rng = random.Random(seed)
    outcomes: List[PropertyTestOutcome] = []

    for mod in modules:
        for fn in mod.functions:
            if fn.is_async or fn.is_private or not fn.parameters:
                continue
            target = _resolve_callable(fn, root)
            if target is None:
                continue

            req_params = [p for p in fn.parameters if p.kind not in {"vararg", "kwarg"}]
            if not req_params:
                continue

            # 1. Return-type preservation property
            ret_ann = (fn.return_annotation or "").strip()
            builtin_types = {"int": int, "float": float, "str": str, "bool": bool, "list": list, "dict": dict}
            if ret_ann in builtin_types:
                exp_t = builtin_types[ret_ann]
                passed = True
                counter = None
                for _ in range(trials):
                    kwargs = {p.name: _fuzz_value_for_param(p, rng) for p in req_params}
                    try:
                        res = target(**kwargs)
                        if not isinstance(res, exp_t):
                            passed = False
                            counter = f"args={kwargs!r} -> {res!r} ({type(res).__name__})"
                            break
                    except (ValueError, TypeError, ZeroDivisionError):
                        continue
                    except Exception as exc:
                        passed = False
                        counter = f"args={kwargs!r} raised {type(exc).__name__}: {exc}"
                        break
                outcomes.append(
                    PropertyTestOutcome(
                        function_name=f"{mod.module_name}.{fn.qualname}",
                        property_name="return_type_invariant",
                        description=f"Output always satisfies `{ret_ann}` for valid domain inputs",
                        trials=trials,
                        passed=passed,
                        counterexample=counter,
                    )
                )

            # 2. Idempotence for unary normalization/sorting functions
            if len(req_params) == 1 and any(
                kw in fn.name.lower() for kw in ("normalize", "clean", "sort", "dedup", "clamp", "abs", "strip")
            ):
                passed = True
                counter = None
                for _ in range(trials):
                    val = _fuzz_value_for_param(req_params[0], rng)
                    try:
                        once = target(val)
                        twice = target(once)
                        if once != twice:
                            passed = False
                            counter = f"f({val!r})={once!r} != f(f({val!r}))={twice!r}"
                            break
                    except Exception:
                        continue
                outcomes.append(
                    PropertyTestOutcome(
                        function_name=f"{mod.module_name}.{fn.qualname}",
                        property_name="idempotence",
                        description=f"f(f(x)) == f(x) for `{fn.name}`",
                        trials=trials,
                        passed=passed,
                        counterexample=counter,
                    )
                )

            # 3. Commutativity for symmetric binary functions
            if len(req_params) == 2 and any(
                kw in fn.name.lower() for kw in ("add", "sum", "mul", "multiply", "merge", "union", "intersect")
            ):
                passed = True
                counter = None
                for _ in range(trials):
                    a = _fuzz_value_for_param(req_params[0], rng)
                    b = _fuzz_value_for_param(req_params[0], rng)
                    try:
                        r1 = target(a, b)
                        r2 = target(b, a)
                        if r1 != r2:
                            passed = False
                            counter = f"f({a!r}, {b!r})={r1!r} != f({b!r}, {a!r})={r2!r}"
                            break
                    except Exception:
                        continue
                outcomes.append(
                    PropertyTestOutcome(
                        function_name=f"{mod.module_name}.{fn.qualname}",
                        property_name="commutativity",
                        description=f"f(a, b) == f(b, a) for `{fn.name}`",
                        trials=trials,
                        passed=passed,
                        counterexample=counter,
                    )
                )

    return outcomes
