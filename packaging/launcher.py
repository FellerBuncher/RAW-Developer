"""Entry point of the Windows program (RAWDeveloper.exe)."""
import os
import sys

if __name__ == "__main__":
    if sys.stdout is None:                 # a windowed program has no console
        sys.stdout = sys.stderr = open(os.devnull, "w")
    from raw_developer.__main__ import main
    sys.exit(main())
