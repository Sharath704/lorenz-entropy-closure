"""Reproduces everything in order. Run: python run_all.py"""

import subprocess
import sys
import time

for name in (
    "lorenz_common",
    "resolved_2d",
    "closed_model",
    "bifurcation",
    "check_results",
    "figures",
):
    print("=====", name + ".py", flush=True)
    t = time.time()
    subprocess.run([sys.executable, name + ".py"], check=True)
    print(f"({time.time()-t:.0f} s)", flush=True)
