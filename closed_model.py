"""Closed Lorenz model: Y' = (1-phi) r X - Y - X Z (pressure work kept in the heat equation).
Writes closed_model.npz. Needs numpy; uses resolved_2d.Roll for the resolved comparison.
Chaotic averages: RK4, dt=0.002, 32 members, transient 60, averaging 200 time units each."""

import numpy as np
from resolved_2d import Roll

b = 8 / 3
Pr = 10.0


def f(S, rh):
    return np.array([Pr * (S[1] - S[0]), rh * S[0] - S[1] - S[0] * S[2], S[0] * S[1] - b * S[2]])


def step(S, rh, dt):
    k1 = f(S, rh)
    k2 = f(S + dt / 2 * k1, rh)
    k3 = f(S + dt / 2 * k2, rh)
    k4 = f(S + dt * k3, rh)
    return S + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def budget(X, Y, Z, r, p):  # thermal, viscous, boundary rates in units of s_cond
    return 1 + 2 / (b * r * r) * (Y**2 + b * Z**2), 2 * p * X**2 / (b * r), 1 + 2 * Z / r


def sweep(rs, ps, n=32, trans=60.0, T=200.0, dt=0.002):
    r = np.array(rs, float)[:, None, None]
    p = np.array(ps)[None, :, None]
    rh = (1 - p) * r
    g = np.random.default_rng(2)
    S = np.array([1.0, 1, 1])[:, None, None, None] + g.normal(size=(3, len(rs), len(ps), n))
    for _ in range(int(trans / dt)):
        S = step(S, rh, dt)
    A = 0
    N = int(T / dt)
    for _ in range(N):
        S = step(S, rh, dt)
        A = A + np.array(budget(*S, r, p))
    return A / N


if __name__ == "__main__":
    rs = [50, 100, 200]
    ps = np.arange(0.05, 0.96, 0.05)
    M = sweep(rs, ps)
    m = M.mean(-1)
    sh = M[1] / (M[0] + M[1])
    print("max |closure| rel", np.abs((m[0] + m[1]) / m[2] - 1).max())
    for i, r in enumerate(rs):
        rh = (1 - ps) * r
        c = rh > 24.7368
        s = sh[i].mean(-1)
        j = np.argmax(np.where(c, s, 0))
        print(
            r,
            "max chaotic share %.4f+-%.4f at phi=%.2f" % (s[j], sh[i][j].std(ddof=1) / 32**0.5, ps[j]),
            "finite-r bound %.4f" % ((np.sqrt(3 - 2 / r) - 1) ** 2 / 2),
        )
    R = Roll(30, 30)
    pr = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93])
    N = []
    for q in pr:
        h = (1 - q) * 28
        dt = min(2e-3, 1.2e-3 / h)
        N.append(R.solve(h, dt, 30)[0])
    N = np.array(N)
    res = pr * (1 - pr) * (N - 1) / (1 + (1 - pr) * (N - 1))
    print("resolved r=28 share", dict(zip(pr, res.round(4))), "Nu_B", N.round(3))
    S = np.array([1.0, 1, 1])
    r, p = 60.0, 0.3
    dt = 0.002
    for _ in range(30000):
        S = step(S, (1 - p) * r, dt)
    tr = np.empty((10000, 3))
    for i in range(10000):
        S = step(S, (1 - p) * r, dt)
        tr[i] = S
    np.savez("closed_model.npz", rs=rs, ps=ps, share=sh.mean(-1), pr=pr, res=res, tr=tr)
