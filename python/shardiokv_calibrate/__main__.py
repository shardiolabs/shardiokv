"""Allow running `python3 -m shardiokv_calibrate` cleanly without RuntimeWarning."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
