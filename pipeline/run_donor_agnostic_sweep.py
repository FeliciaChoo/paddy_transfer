"""Deprecated shim: the donor-agnostic designs now live in pipeline/run_benchmark_sweep.py (--design logo | pairs). Same flags, same results."""
import os
import runpy
import sys

if __name__ == "__main__":
    if "--design" not in sys.argv:
        sys.argv += ["--design", "logo"]            # the old script defaulted to logo
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_benchmark_sweep.py"), run_name="__main__")
