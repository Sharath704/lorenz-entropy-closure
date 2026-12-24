"""Steady 2D stress-free Rayleigh-Benard rolls, spectral Galerkin (Pr=10, a=pi/sqrt2).
psi=sum A_mn sin(m a x) sin(n pi z), theta=sum B_mn cos(m a x) sin(n pi z), m+n even.
Writes resolved_2d.csv; prints Nu from the plate gradient, <w theta>, <|grad T|^2> and dissipation."""

import numpy as np

a = np.pi / np.sqrt(2)
Pr = 10.0
Rac = 27 * np.pi**4 / 4


class Roll:
    def __init__(s, M, N):
        nx, nz = 2 * M + 2, 2 * N + 2
        x = (np.arange(nx) + 0.5) * np.pi / a / nx
        z = (np.arange(nz) + 0.5) / nz
        m = np.arange(M + 1)
        n = np.arange(1, N + 1)
        s.m, s.n = m, n
        s.Sx, s.Cx = np.sin(np.outer(x, m * a)), np.cos(np.outer(x, m * a))
        s.Sz, s.Cz = np.sin(np.outer(z, n * np.pi)), np.cos(np.outer(z, n * np.pi))
        s.wx = np.where(m == 0, 1, 2) / nx
        s.wz = 2 / nz
        s.K = (m[:, None] * a) ** 2 + (n[None, :] * np.pi) ** 2
        s.par = (m[:, None] + n[None, :]) % 2 == 0

    def J(s, A, G, kind):
        am = (s.m * a)[:, None]
        bn = (s.n * np.pi)[None, :]
        px = s.Cx @ (am * A) @ s.Sz.T
        pz = s.Sx @ (A * bn) @ s.Cz.T
        if kind == "s":
            gx = s.Cx @ (am * G) @ s.Sz.T
            gz = s.Sx @ (G * bn) @ s.Cz.T
            P = s.Sx
        else:
            gx = -s.Sx @ (am * G) @ s.Sz.T
            gz = s.Cx @ (G * bn) @ s.Cz.T
            P = s.Cx
        return s.wx[:, None] * (P.T @ (px * gz - pz * gx) @ s.Sz) * s.wz * s.par

    def solve(s, r, dt, T, phi=0.0):  # phi: pressure work kept in the heat equation
        A = np.zeros((len(s.m), len(s.n)))
        B = A.copy()
        e = np.sqrt(max(8 / 3 * (r - 1), 0.1))
        am = (s.m * a)[:, None]
        A[1, 0] = np.sqrt(2) * 1.5 * np.pi**2 / (a * np.pi) * e
        B[1, 0] = np.sqrt(2) / (np.pi * r) * e
        B[0, 1] = -(r - 1) / (np.pi * r)
        W = -s.K * A
        old = None
        for i in range(int(T / dt)):
            NW = -s.J(A, W, "s") - Pr * r * Rac * am * B
            NB = -s.J(A, B, "c") + (1 - phi) * am * A
            if old is None:
                old = (NW, NB)
            W = (W + dt * (1.5 * NW - 0.5 * old[0])) / (1 + dt * Pr * s.K)
            Bn = (B + dt * (1.5 * NB - 0.5 * old[1])) / (1 + dt * s.K)
            old = (NW, NB)
            d = np.abs(Bn - B).max() / dt
            B = Bn
            A = -W / s.K
            if i > 200 and d < 1e-8:
                break
        c = np.where(s.m == 0, 1, 0.5)[:, None] * 0.5
        return (
            1 - (B[0] * s.n * np.pi).sum(),
            1 + (c * am * A * B)[1:].sum(),
            1 + (c * s.K * B * B).sum(),
            1 + (0.25 * s.K**2 * A * A)[1:].sum() / (r * Rac),
        )


if __name__ == "__main__":
    s = Roll(36, 36)
    out = ["r,Nu_resolved,Nu_Lorenz_steady"]
    for r, dt in {
        1.1: 2e-3,
        1.25: 2e-3,
        1.5: 1e-3,
        2: 1e-3,
        3: 5e-4,
        5: 3e-4,
        8: 2e-4,
        15: 8e-5,
        28: 4e-5,
    }.items():
        q = s.solve(r, dt, 30)
        print(r, ["%.5f" % v for v in q], flush=True)
        out.append("%g,%.5f,%.5f" % (r, q[0], 1 + 2 * (r - 1) / r))
    open("resolved_2d.csv", "w").write("\n".join(out) + "\n")
