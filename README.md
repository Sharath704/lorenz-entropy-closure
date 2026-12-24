# Code for the Lorenz entropy paper

Install the packages, then run everything from this folder:

    pip install -r requirements.txt
    python run_all.py

The full run takes a few minutes. The computed data are included, so `python figures.py` alone redraws every figure in seconds.

| Script | What it does | Used in |
|---|---|---|
| `lorenz_common.py` | Water properties, entropy formulas, Runge-Kutta integrator; writes `sweep.npz`, `bejan.npz` | Tables 1 and 3, Figs. 6, 10, 11 |
| `resolved_2d.py` | Resolved two-dimensional rolls (spectral Galerkin); writes `resolved_2d.csv` | Table 2, Fig. 6(a) |
| `closed_model.py` | Lorenz model with pressure work, and the resolved share; writes `closed_model.npz` | Section 13.6, Figs. 8, 9 |
| `bifurcation.py` | Local maxima of the entropy rates; writes `bifurcation.npz` | Fig. 7 |
| `check_results.py` | Prints the numbers quoted in the text and in Tables 1 and 3 | Section 13 |
| `figures.py` | Draws Figs. 1-11 | All figures |
| `run_all.py` | Runs all of the above in order | |

Functions in `figures.py` are named after the figures; the list `ALL` at the end links each file name to its function.
Colours, fonts and line styles are set at the top of `figures.py`. If Times New Roman is not installed, another serif font is used.

## Author

Sharath Ramesh, Department of Mechanical Engineering, Ramaiah Institute of Technology, Bengaluru, India.
ORCID: https://orcid.org/0009-0002-9803-1640

The code was written with the assistance of Claude (Anthropic).

## Citing and licence

See `CITATION.cff` for how to cite this code. It is released under the MIT licence (see `LICENSE`).
