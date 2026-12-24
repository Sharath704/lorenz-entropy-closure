"""Local maxima of the entropy rates (bifurcation diagrams). Writes bifurcation.npz.
RK4, dt=0.004, start near a fixed point, transient 300, record 40 time units. Steady states give one value."""

import numpy as np

b = 8 / 3
Pr = 10.0


def run(r, p, trans=300.0, T=40.0, dt=0.004):
    rh = (1 - p) * r
    q = np.sqrt(np.maximum(b * (rh - 1), 0))
    S = np.array([q + 0.3, q - 0.2, np.maximum(rh - 1, 0) + 0.4])
    f = lambda S: np.array([Pr * (S[1] - S[0]), rh * S[0] - S[1] - S[0] * S[2], S[0] * S[1] - b * S[2]])

    def st(S):
        k1 = f(S)
        k2 = f(S + dt / 2 * k1)
        k3 = f(S + dt / 2 * k2)
        k4 = f(S + dt * k3)
        return S + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    for _ in range(int(trans / dt)):
        S = st(S)
    out = np.empty((int(T / dt), 2, len(r)))
    for i in range(len(out)):
        S = st(S)
        out[i, 0] = 1 + 2 / (b * r * r) * (S[1] ** 2 + b * S[2] ** 2)
        out[i, 1] = S[0] ** 2
    return out


def maxima(x, y):
    P, Q = [], []
    for j in range(len(x)):
        v = y[:, j]
        if np.ptp(v) < 1e-3 * (abs(v.mean()) + 1e-9):
            m = v[-1:]
        else:
            k = np.where((v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:]))[0] + 1
            m = v[k]
        P += [x[j]] * len(m)
        Q += list(m)
    return np.array(P), np.array(Q)


if __name__ == "__main__":
    r = np.arange(0.4, 160.01, 0.2)
    o = run(r, 0 * r)
    p = np.arange(0, 0.99, 0.0025)
    c = run(np.full(len(p), 60.0), p)
    np.savez("bifurcation.npz", th=maxima(r, o[:, 0]), vis=maxima(r, o[:, 1]), cl=maxima(p, c[:, 0]))
