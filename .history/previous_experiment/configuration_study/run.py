"""Run from any working directory: python path/to/configuration_study/run.py --help."""
import sys
from cbir_study.cli import main

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    raise SystemExit(main())
