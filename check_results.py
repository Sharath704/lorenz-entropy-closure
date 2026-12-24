"""Prints the numbers quoted in the text and in Tables 1 and 3. Needs sweep.npz and bejan.npz (lorenz_common.py)."""

import os
import numpy as np
from lorenz_common import HERE, T0, b, dT, phi, rH, Qin, scond, svisc, trajectory
from resolved_2d import Roll

sweep = np.load(os.path.join(HERE, "sweep.npz"))
near = np.load(os.path.join(HERE, "bejan.npz"))
i28 = list(sweep["rs"]).index(28)
Z28, X28 = sweep["m"][3, i28], sweep["m"][0, i28]


def Zmean(r):
    """Mean Z of the Lorenz model at reduced Rayleigh number r."""
    if r <= 1:
        return 0.0
    return r - 1.0 if r < rH else float(np.interp(r, near["rh"], near["Z"]))


print("Table 1 (h = 1 cm)")
h = 0.01
for r in (3, 15, 28):
    Zm, X2 = (r - 1, b * (r - 1)) if r < rH else (Z28, X28)
    nu = 1 + 2 * Zm / r
    th, vi = scond(r, h) * nu, svisc(h) * X2
    print(
        f"  r={r}: dT={dT(r,h):.4f} K  Nu={nu:.3f}  s_cond={scond(r,h):.3e}  s_th={th:.3e}  s_vis={vi:.3e}"
        f"  ratio={vi/th:.2e}  Q={Qin(r,h,Zm):.3g}  eta_m={vi*T0/Qin(r,h,Zm):.3e}  Carnot={dT(r,h)/T0:.2e}"
    )
print(
    f"  <Z> at r=28: {Z28:.4f} +- {sweep['se'][3, i28]:.4f};  <XY>/<X^2>-1 = {sweep['m'][1, i28]/X28-1:.1e}"
)

print("Section 13.3: one trajectory of 4000 time units at r = 28")
r = 28
_, (X, Y, Z) = trajectory(r, 4000.0)
th, bd, vi = 1 + 2 / (b * r * r) * (Y**2 + b * Z**2), 1 + 2 * Z / r, X**2
d = th - bd
print(f"  sd/mean: volume {th.std()/th.mean():.3f}, boundary {bd.std()/bd.mean():.3f}")
print(
    f"  difference: rms {np.sqrt((d**2).mean()):.3f}, range {d.min():.2f} to {d.max():.2f} (units of s_cond)"
)
print(
    f"  viscous: peak/mean {vi.max()/vi.mean():.2f}, below 0.1 mean {100*(vi<.1*vi.mean()).mean():.1f}% of the time,"
    f" correlation with thermal {np.corrcoef(vi, th)[0,1]:.3f}"
)
s = scond(r, h)
print(
    f"  ranges at 1 cm: s_th {th.min()*s:.3e} to {th.max()*s:.3e}, s_vis {vi.min()*svisc(h):.1e} to {vi.max()*svisc(h):.3e},"
    f" Q {Qin(r,h,Z.min()):.3g} to {Qin(r,h,Z.max()):.3g}"
)

print("Table 3 (water, T0 = 283.15 K): 1-Be and 1-Be_conv of the usual model, 1-Be of the closed model")
for r in (3, 15, 28):
    nu = 1 + 2 * Zmean(r) / r
    for h in (0.003, 0.005, 0.01, 0.1, 0.5):
        p = float(phi(r, h))
        R = p * (nu - 1) / nu
        n = 2 * Zmean((1 - p) * r) / r
        closed = f"{p*n/(1+n):.3g}" if n > 0 else "no convection"
        print(
            f"  r={r:2d} h={100*h:4.1f} cm  dT={dT(r,h):.3g} K  phi={p:.3g}  {R/(1+R):.3g}  {p/(1+p):.3g}  {closed}"
        )

print("Depths in cm (Section 13.7)")
for r in (3, 15, 28):
    nu = 1 + 2 * Zmean(r) / r
    c = phi(r, 1.0)
    zeta = 3 - 2 / r
    best = (zeta - zeta**0.5) / 2
    depth = lambda p: 100 * (p / c) ** 0.25
    print(
        f"  r={r:2d}: usual Be=1/2 at {depth(nu/(nu-1)):.1f}, usual Be_conv=1/2 at {depth(1):.1f}, closed Be_conv=1/2 at {depth(.5):.1f},"
        f" lowest closed Be={1-(zeta**.5-1)**2/2:.3f} at {depth(best):.1f} (phi={best:.3f}), convection stops at {depth(1-1/r):.1f}"
    )

print("Section 13.6: resolved rolls with pressure work solved directly, r = 28, phi = 0.5")
p = 0.5
wall, flux, th, vis = Roll(30, 30).solve(28, 4e-5, 30, phi=p)
v = p * (vis - 1)
print(
    f"  s_th={th:.6f}  s_vis={v:.6f}  boundary={wall:.6f}  budget error={th+v-wall:.1e}  viscous share={v/(th+v):.4f}"
)
