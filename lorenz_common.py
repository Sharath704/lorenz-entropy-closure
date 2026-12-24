"""Lorenz-truncation entropy budget: numbers, table and figures of the paper.
Needs numpy, matplotlib; reads resolved_2d.csv (written by resolved_2d.py).
RK4, dt=0.005, 64 members, transient 200, averaging 400 per member (units of 1/delta_1)."""

import numpy as np
import csv
import sys
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
Pr, b, a = 10.0, 8 / 3, np.pi / np.sqrt(2)
d1 = a * a + np.pi**2
Rac = d1**3 / a**2
# water near 283.15 K (T0 = mean layer temperature)
g, T0, k, mu, rho, cp, beta = 9.81, 283.15, 0.58, 1.31e-3, 999.7, 4192.0, 8.83e-5
nu, kap = mu / rho, k / (rho * cp)
rH = Pr * (Pr + b + 3) / (Pr - b - 1)
dT = lambda r, h: r * Rac * nu * kap / (g * beta * h**3)
scond = lambda r, h: 2 * np.pi * k * dT(r, h) ** 2 / (a * T0**2)
svisc = lambda h: mu * kap**2 * d1 * Rac / (np.pi * a * h**2 * T0)  # times X^2
Qin = lambda r, h, Z: 2 * np.pi * k * dT(r, h) / a * (1 + 2 * Z / r)
phi = lambda r, h: g * beta * T0 * h / (cp * dT(r, h))  # adiabatic / imposed temperature difference
f = lambda S, r: np.array([Pr * (S[1] - S[0]), r * S[0] - S[1] - S[0] * S[2], S[0] * S[1] - b * S[2]])


def step(S, r, dt):
    k1 = f(S, r)
    k2 = f(S + dt / 2 * k1, r)
    k3 = f(S + dt / 2 * k2, r)
    k4 = f(S + dt * k3, r)
    return S + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def averages(rs, members=64, trans=200.0, T=400.0, dt=0.005, seed=0):
    r = np.asarray(rs, float)[:, None]
    rng = np.random.default_rng(seed)
    S = np.array([1.0, 1.0, 1.0])[:, None, None] + rng.normal(size=(3, len(rs), members))
    for _ in range(int(trans / dt)):
        S = step(S, r, dt)
    acc = 0
    n = int(T / dt)
    for _ in range(n):
        S = step(S, r, dt)
        X, Y, Z = S
        acc = acc + np.array([X * X, X * Y, Y * Y, Z, Z * Z])
    return acc / n  # (5, r, member)


def trajectory(r, T, trans=200.0, dt=0.005, S0=(1.0, 1.0, 1.0)):
    S = np.array(S0)
    for _ in range(int(trans / dt)):
        S = step(S, r, dt)
    out = np.empty((int(T / dt), 3))
    for i in range(len(out)):
        S = step(S, r, dt)
        out[i] = S
    return np.arange(len(out)) * dt, out.T


if __name__ == "__main__":  # averages behind Table 1 and Figs 4-5
    rs = [25, 26, 28, 30, 35, 40, 45, 50, 55, 60]
    M = averages(rs)
    m = M.mean(2)
    se = M.std(2, ddof=1) / 8
    np.savez(os.path.join(HERE, "sweep.npz"), rs=rs, m=m, se=se)
    for r in (3, 15, 28):
        Zm, Xm = (r - 1, b * (r - 1)) if r < rH else (m[3, rs.index(r)], m[0, rs.index(r)])
        h = 0.01
        Nu = 1 + 2 * Zm / r
        print(
            r,
            "dT %.3f K  Nu %.4f  s_cond %.3e  s_th %.3e  s_vis %.3e  Q %.3f  phi %.3e"
            % (dT(r, h), Nu, scond(r, h), scond(r, h) * Nu, svisc(h) * Xm, Qin(r, h, Zm), phi(r, h)),
        )
    q = [24.8, 25.2, 25.7, 26.3, 27.0, 28.0]
    np.savez(os.path.join(HERE, "bejan.npz"), rh=q, Z=averages(q)[3].mean(1))  # Fig. 11
