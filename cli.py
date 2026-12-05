"""Compatibility entry point: `python cli.py ...` behaves exactly like `python main.py ...`."""
from neuracpu.cli import main


if __name__ == "__main__":
    main()
