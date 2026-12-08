"""Allow running ``python -m testpilot``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
