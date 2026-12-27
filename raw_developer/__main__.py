"""`python -m raw_developer` opens the app; with a command (export, check) it runs without a window."""
import sys


def main() -> int:
    from .cli import COMMANDS
    if len(sys.argv) > 1 and (sys.argv[1] in COMMANDS or sys.argv[1].startswith("-")):
        from .cli import main as cli_main
        return cli_main(sys.argv[1:])
    from .gui.app import run
    return run(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
