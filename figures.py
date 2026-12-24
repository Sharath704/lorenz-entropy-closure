"""Figures of the paper in SciencePlots style. Run: python figures.py   (pip install scienceplots)"""

import os
import glob
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
import scienceplots
from lorenz_common import *

for q in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"):
    fm.fontManager.addfont(q)
plt.style.use(["science", "no-latex", "grid"])
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "STIXGeneral"],
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "grid.linestyle": "-",
        "grid.alpha": 1.0,
        "grid.color": "0.88",
        "grid.linewidth": 0.4,
        "savefig.dpi": 300,
        "savefig.bbox": None,
        "axes.formatter.use_mathtext": True,
    }
)
NAVY = LinearSegmentedColormap.from_list("navy_crimson", ["#0b2e6b", "#3a1a78", "#6a1070", "#8c1a4b"])
H = 0.01  # reference depth, 1 cm


def lab(ax, s, x=0.0, y=1.03):
    ax.text(x, y, "(" + s + ")", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5)


def rates(r, X, Y, Z):
    return scond(r, H) * (1 + 2 / (b * r * r) * (Y**2 + b * Z**2)), svisc(H) * X**2


def path(r):  # transients at r=3,15; attractor at r=28
    return trajectory(r, 40.0 if r < 20 else 100.0, trans=0.0 if r < 20 else 50.0, S0=(1.0, 1.0, 1.0))


def fig_schematic():
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1.45, 1]}, layout="constrained"
    )
    L = 2 * np.pi / a
    x, z = np.meshgrid(np.linspace(0, L, 200), np.linspace(0, 1, 100))
    ax.grid(False)
    ax.contour(
        x,
        z,
        np.sin(a * x) * np.sin(np.pi * z),
        [-0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9],
        colors="navy",
        linewidths=0.9,
    )
    K = dict(arrowstyle="-|>", color="darkred", lw=1.8)
    for xx, s in ((0.09, 1), (L / 2, -1), (L - 0.09, 1)):
        ax.annotate("", (xx, 0.5 + 0.2 * s), (xx, 0.5 - 0.2 * s), arrowprops=K)
    for xc, s in ((L / 4, 1), (3 * L / 4, -1)):
        ax.annotate("", (xc + 0.28 * s, 0.95), (xc - 0.28 * s, 0.95), arrowprops=K)
        ax.annotate("", (xc - 0.28 * s, 0.05), (xc + 0.28 * s, 0.05), arrowprops=K)
    ax.set(xlim=(0, L), ylim=(0, 1), xticks=[0, L / 2, L], yticks=[0, 1])
    ax.set_xticklabels(["0", r"$\pi/a$", r"$2\pi/a$"])
    ax.minorticks_off()
    ax.tick_params(length=0)
    ax.text(0.75 * L, -0.08, "$x$", ha="center", va="center")
    ax.set_ylabel("$z$", labelpad=-4)
    for s, c in (("top", "tab:blue"), ("bottom", "orangered")):
        ax.spines[s].set(color=c, linewidth=4)
    ax.set_title("Cold plane $T_{cold}$:  $w=0,\\ \\partial u/\\partial z=0,\\ \\theta=0$", pad=6)
    ax.text(
        L / 2,
        -0.24,
        "Hot plane $T_{hot}$:  $w=0,\\ \\partial u/\\partial z=0,\\ \\theta=0$",
        ha="center",
        va="center",
    )
    lab(ax, "a", -0.09, 1.04)
    bx.set(xlim=(0, 10), ylim=(0, 10))
    bx.axis("off")
    lab(bx, "b", 0, 1.04)

    def box(x, y, t, c):
        bx.text(x, y, t, ha="center", va="center", bbox=dict(boxstyle="round,pad=.5", fc=c, ec="k", lw=0.8))

    box(4, 8.6, "Buoyancy power $P_b$", "#e6f4ea")
    box(4, 5.1, "Kinetic energy $K$ of the roll", "#edf1fb")
    box(4, 1.6, "Viscous dissipation $D$", "#fdf2e4")
    for p, q in (((4, 7.7), (4, 6.05)), ((4, 4.2), (4, 2.55))):
        bx.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5, shrinkA=0, shrinkB=0))
    bx.text(4.3, 3.35, "$dK/dt=P_b-D$", va="center")
    bx.annotate(
        "",
        (9.4, 9.5),
        (9.4, 0.6),
        arrowprops=dict(arrowstyle="-|>", color="orangered", lw=1.8, shrinkA=0, shrinkB=0),
    )
    bx.text(8.95, 5.1, "$\\dot Q_{in}=\\dot Q_{out}$", rotation=90, ha="center", va="center", color="#b83000")
    return fig


def fig_attractor():
    fig = plt.figure(figsize=(6.6, 2.75))
    for i, r in enumerate((3, 15, 28)):
        t, (X, Y, Z) = path(r)
        s = sum(rates(r, X, Y, Z))
        e = int(np.floor(np.log10(s.max())))
        ax = fig.add_axes([0.0 + i * 0.333, 0.16, 0.315, 0.78], projection="3d")
        m = ax.scatter(X, Y, Z, c=s / 10**e, s=0.7, cmap=NAVY, lw=0, rasterized=True)
        ax.view_init(24, -60)
        ax.set_box_aspect(None, zoom=0.86)
        for A in (ax.xaxis, ax.yaxis, ax.zaxis):
            A.pane.fill = False
            A.pane.set_edgecolor("0.6")
            A._axinfo["grid"].update(color=(0.6, 0.6, 0.6, 0.5), linewidth=0.3)
            A.set_major_locator(mt.MaxNLocator(4))
        ax.tick_params(pad=-3, labelsize=7)
        ax.set_xlabel("$X$", labelpad=-8)
        ax.set_ylabel("$Y$", labelpad=-8)
        ax.set_zlabel("$Z$", labelpad=-9)
        fig.text(0.02 + i * 0.333, 0.93, "(%s)  $r=%d$" % ("abc"[i], r), fontsize=9.5)
        c = fig.colorbar(
            m, cax=fig.add_axes([0.055 + i * 0.333, 0.135, 0.23, 0.025]), orientation="horizontal"
        )
        c.set_label(r"$\dot s_{gen}$  ($10^{%d}$ W K$^{-1}$ m$^{-1}$)" % e, fontsize=8, labelpad=1)
        c.ax.tick_params(labelsize=7)
        c.locator = mt.MaxNLocator(5)
        c.update_ticks()
    return fig


def fig_contours():  # total rate at h=1 cm; planes through the fixed point (Z=r-1, Y=sqrt(b(r-1))) and X=0
    fig, ax = plt.subplots(3, 3, figsize=(6.6, 6.1), layout="constrained")
    for i, (r, x, y, zm) in enumerate(((3, 4, 4.5, 5), (15, 14, 18, 27), (28, 20, 30, 52))):
        X = np.linspace(-x, x, 200)
        Y = np.linspace(-y, y, 200)
        Z = np.linspace(0, zm, 200)
        Zf, Yf = r - 1.0, np.sqrt(b * (r - 1))
        e = int(np.floor(np.log10(scond(r, H) * (1 + 2 / (b * r * r) * (y * y + b * zm * zm)))))
        for k, (u, v, F, m, t) in enumerate(
            (
                (X, Y, lambda p, q: sum(rates(r, p, q, Zf)), "hot_r", f"$Z={Zf:.0f}$"),
                (X, Z, lambda p, q: sum(rates(r, p, Yf, q)), "hot_r", f"$Y={Yf:.2f}$"),
                (Y, Z, lambda p, q: sum(rates(r, 0 * p, p, q)), "Blues", "$X=0$"),
            )
        ):
            U, V = np.meshgrid(u, v)
            A = ax[i, k]
            S = F(U, V) / 10.0**e
            L = mt.MaxNLocator(24).tick_values(S.min(), S.max())
            c = A.contourf(U, V, S, L, cmap=m)
            A.contour(U, V, S, L[::4], colors="k", linewidths=0.45, alpha=0.6)
            A.grid(False)
            A.set_xlabel(("$X$", "$X$", "$Y$")[k], labelpad=1)
            A.set_ylabel(("$Y$", "$Z$", "$Z$")[k], labelpad=1)
            A.set_title(f"      $r={r}$,  {t}", fontsize=8.5)
            lab(A, "abcdefghi"[3 * i + k], -0.05, 1.02)
            q = fig.colorbar(c, ax=A, pad=0.03, aspect=22)
            q.locator = mt.MaxNLocator(5)
            q.update_ticks()
            q.ax.tick_params(labelsize=7)
            q.ax.minorticks_off()
            if k == 2:
                q.set_label(r"$\dot s_{gen}$ ($10^{%d}$ W K$^{-1}$ m$^{-1}$)" % e, fontsize=8)
    return fig


def fig_portraits():
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.45), layout="constrained")
    for i, (r, c) in enumerate(((3, "blue"), (15, "darkorange"), (28, "purple"))):
        t, (X, Y, Z) = path(r)
        p, q = rates(r, X, Y, Z)
        ax[i].plot(p * 1e4, q * 1e11, color=c, lw=0.6, alpha=0.85)
        ax[i].set(title=f"$r={r}$", xlabel=r"$\dot s_{th}$ ($10^{-4}$ W K$^{-1}$ m$^{-1}$)")
        ax[i].margins(0.06)
        lab(ax[i], "abc"[i])
    ax[0].set_ylabel(r"$\dot s_{vis}$ ($10^{-11}$ W K$^{-1}$ m$^{-1}$)")
    return fig


RS = ((3, "blue", "-"), (15, "darkorange", "--"), (28, "purple", "-."))  # one colour and dash per r


def top(ax, n, **k):
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=n,
        handlelength=2.4,
        columnspacing=1.6,
        borderpad=0.2,
        **k,
    )


def fig_series():
    t, (X, Y, Z) = trajectory(28, 20.0, trans=100)
    r = 28
    fig, ax = plt.subplots(
        2, 1, figsize=(6.6, 3.9), sharex=True, layout="constrained", height_ratios=[1.35, 1]
    )
    ax[0].plot(
        t, 1 + 2 / (b * r * r) * (Y**2 + b * Z**2), color="blue", lw=1.1, label=r"$\dot s_{th}$, volume"
    )
    ax[0].plot(t, 1 + 2 * Z / r, "--", color="darkorange", lw=1.3, label=r"$\dot S_{bd}$, boundary")
    ax[1].plot(t, X**2 / 62.80, color="purple", lw=1.1)
    ax[0].set(ylim=(0, 7), yticks=[0, 2, 4, 6], ylabel=r"rate$\,/\,\dot s_{cond}$")
    ax[1].set(ylabel=r"$\dot s_{vis}/\langle\dot s_{vis}\rangle$", xlabel=r"$\tau$")
    top(ax[0], 2)
    for i in (0, 1):
        ax[i].margins(x=0.01, y=0.08)
        lab(ax[i], "ab"[i])
    return fig


def fig_nu():
    S = np.load(os.path.join(HERE, "sweep.npz"))
    R = np.genfromtxt(os.path.join(HERE, "resolved_2d.csv"), delimiter=",", names=True)
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.7), layout="constrained")
    q = S["rs"]
    r = np.linspace(1.02, rH, 300)

    def two(k, f1, y2, c):
        ax[k].plot(r, f1(r), color=c, lw=1.6, label="Lorenz, steady")
        ax[k].plot(q, y2, "o-", color=c, ms=3.2, lw=0.9, mfc="w", label="Lorenz, chaotic")

    two(0, lambda r: 2 * (r - 1) / r, 2 * S["m"][3] / q, "darkorange")
    ax[0].plot(R["r"], R["Nu_resolved"] - 1, "s-", color="green", ms=3.2, lw=0.9, label="Resolved 2D")
    ax[0].set(ylim=(-0.15, 8.2), yticks=range(0, 9, 2), ylabel=r"$\mathrm{Nu}-1$")
    ax[0].legend(loc="upper left", fontsize=7.5)
    two(1, lambda r: scond(r, H) * (1 + 2 * (r - 1) / r), scond(q, H) * (1 + 2 * S["m"][3] / q), "blue")
    two(2, lambda r: svisc(H) * b * (r - 1), svisc(H) * S["m"][0], "purple")
    for k, l in (
        (1, r"$\langle\dot s_{th}\rangle$ (W K$^{-1}$ m$^{-1}$)"),
        (2, r"$\langle\dot s_{vis}\rangle$ (W K$^{-1}$ m$^{-1}$)"),
    ):
        ax[k].set(yscale="log", ylabel=l)
    for k in range(3):
        ax[k].set(xlabel="$r$", xlim=(-1, 62))
        lab(ax[k], "abc"[k])
    return fig


def fig_window():
    S = np.load(os.path.join(HERE, "sweep.npz"))
    fig, ax = plt.subplots(figsize=(4.2, 3.0), layout="constrained")
    h = np.logspace(np.log10(0.002), 0, 300)
    for r, c, d in RS:
        Zm = r - 1 if r < rH else S["m"][3][list(S["rs"]).index(28)]
        Nu = 1 + 2 * Zm / r
        ax.plot(h * 100, (Nu - 1) / Nu * phi(r, h), d, color=c, lw=1.4, label=f"$r={r}$")
    ax.axhline(1, color="k", lw=0.8, ls=":")
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="$h$ (cm)",
        ylabel=r"$\langle\dot s_{vis}\rangle/\langle\dot s_{th}\rangle$",
        xlim=(0.18, 110),
        ylim=(1e-11, 1e4),
        yticks=[1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1, 100],
        xticks=[0.2, 0.5, 1, 2, 5, 10, 20, 50, 100],
    )
    ax.xaxis.set_major_formatter(mt.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_locator(mt.NullLocator())
    ax.yaxis.set_minor_locator(mt.NullLocator())
    ax.text(0.22, 3, "Carnot limit", va="bottom", fontsize=8)
    ax.legend(loc="lower right", handlelength=2.8)
    return fig


def fig_share():
    Q = np.load(os.path.join(HERE, "closed_model.npz"))
    fig, ax = plt.subplots(figsize=(4.8, 3.3), layout="constrained")
    p = np.linspace(0, 1, 1001)
    N = np.clip(2 * (1 - p) - 2 / 28, 0, None)
    ax.plot(p, p * N / (1 + N), color="blue", lw=1.4, label="Lorenz, steady, $r=28$")
    ax.plot(Q["ps"], Q["share"][2], "o", color="purple", ms=3.8, mfc="w", label="Lorenz, computed, $r=200$")
    ax.plot(Q["pr"], Q["res"], "s-", color="green", ms=3.4, lw=0.9, label="Resolved 2D, $r=28$")
    ax.axhline(2 - 3**0.5, color="k", lw=0.8, ls="--")
    ax.text(0.01, 0.272, r"$2-\sqrt{3}$ (Lorenz bound)", va="bottom", fontsize=8)
    ax.set(
        xlabel=r"$\varphi$",
        ylabel=r"$\Sigma=\langle\dot s_{vis}\rangle/\langle\dot s_{gen}\rangle$",
        xlim=(-0.02, 1.02),
        ylim=(0, 0.38),
    )
    top(ax, 2)
    return fig


def fig_closure():
    X, Y, Z = np.load(os.path.join(HERE, "closed_model.npz"))["tr"].T
    r, p = 60.0, 0.3
    n = 5000
    t = np.arange(n) * 0.002
    th, vi, bd = 1 + 2 / (b * r * r) * (Y**2 + b * Z**2), 2 * p * X**2 / (b * r), 1 + 2 * Z / r
    fig, ax = plt.subplots(2, 1, figsize=(6.6, 4.0), sharex=True, layout="constrained")
    ax[0].plot(t, th[:n], color="blue", lw=1.1, label=r"$\dot s_{th}$")
    ax[0].plot(t, vi[:n], "-.", color="purple", lw=1.1, label=r"$\dot s_{vis}$")
    ax[1].plot(t, (th + vi)[:n], color="black", lw=1.1, label=r"$\dot s_{th}+\dot s_{vis}$")
    ax[1].plot(t, bd[:n], "--", color="darkorange", lw=1.3, label=r"$\dot S_{bd}$")
    for i in (0, 1):
        ax[i].set_ylabel(r"rate$\,/\,\dot s_{cond}$")
        ax[i].margins(x=0.01, y=0.08)
        lab(ax[i], "ab"[i])
        top(ax[i], 2)
    ax[1].set_xlabel(r"$\tau$")
    return fig


def fig_bifurcation():
    Q = np.load(os.path.join(HERE, "bifurcation.npz"))
    fig, A = plt.subplots(2, 2, figsize=(6.6, 5.3), layout="constrained")
    ax = A.ravel()
    r1, t = Q["th"]
    r2, x2 = Q["vis"]
    ph_, cl = Q["cl"]
    vis = svisc(H) * x2  # s_gen: s_vis is 1e-7 of s_th, so its maxima coincide with those of s_th
    D = (
        (
            r1,
            t * scond(r1, H) * 1e2,
            "blue",
            r"$\dot s_{th}$  ($10^{-2}$ W K$^{-1}$ m$^{-1}$)",
            r"Bifurcation diagram  $\dot s_{th}$ vs $r$",
        ),
        (
            r2,
            vis * 1e9,
            "red",
            r"$\dot s_{vis}$  ($10^{-9}$ W K$^{-1}$ m$^{-1}$)",
            r"Bifurcation diagram  $\dot s_{vis}$ vs $r$",
        ),
        (
            r1,
            t * scond(r1, H) * 1e2,
            "black",
            r"$\dot s_{gen}$  ($10^{-2}$ W K$^{-1}$ m$^{-1}$)",
            r"Bifurcation diagram  $\dot s_{gen}$ vs $r$",
        ),
        (
            ph_,
            cl * scond(60, H) * 1e3,
            "darkorange",
            r"$\dot s_{th}$  ($10^{-3}$ W K$^{-1}$ m$^{-1}$)",
            r"Closed model:  $\dot s_{th}$ vs $\varphi$ at $r=60$",
        ),
    )
    for i, (u, v, c, y, ti) in enumerate(D):
        ax[i].grid(False)
        ax[i].plot(u, v, "+", ms=1.3, mew=0.3, color=c, alpha=0.6, rasterized=True)
        ax[i].set(ylabel=y, title=ti, xlabel=r"$r=\mathrm{Ra/Ra}_c$" if i < 3 else r"$\varphi$")
        lab(ax[i], "abcd"[i], -0.08)
        if i < 3:
            top = v.max()
            ax[i].set(xlim=(0, 160), ylim=(-0.04 * top, 1.05 * top))
            ax[i].annotate(
                "Hopf at\n$r_H=24.7368$",
                xy=(rH, v[u < rH].max() + 0.075 * top),
                xytext=(8, 0.52 * top),
                arrowprops=dict(arrowstyle="->", color="k", lw=0.8),
                ha="left",
            )
    ax[3].set(xlim=(-0.01, 1))
    return fig


def fig_bejan():
    Q = np.load(os.path.join(HERE, "bejan.npz"))
    Zb = lambda x: np.where(x < rH, np.clip(x - 1, 0, None), np.interp(x, Q["rh"], Q["Z"]))
    fig, A = plt.subplots(2, 2, figsize=(6.6, 4.7), sharex=True, sharey=True, layout="constrained")
    ax = A.ravel()
    h = np.logspace(0, 2, 3000) * 0.01
    for r, c, d in RS:
        f = phi(r, h)
        N = 1 + 2 * Zb(np.float64(r)) / r
        n = np.where(f < 1, 2 * Zb((1 - f) * r) / r, 0)
        for k, y in enumerate(
            (1 / (1 + f * (N - 1) / N), 1 / (1 + f), 1 - f * n / (1 + n), np.where(n > 0, 1 - f, np.nan))
        ):
            ax[k].plot(h * 100, y, d, color=c, lw=1.4, label=f"$r={r}$")
    for k, l in enumerate(
        (
            r"$\mathrm{Be}$, usual model",
            r"$\mathrm{Be}_{conv}$, usual model",
            r"$\mathrm{Be}$, closed model",
            r"$\mathrm{Be}_{conv}$, closed model",
        )
    ):
        ax[k].axhline(0.5, color="k", lw=0.7, ls=":")
        ax[k].set(title="    " + l)
        lab(ax[k], "abcd"[k], 0, 1.02)
    for q in A[:, 0]:
        q.set_ylabel("Bejan number")
    for q in A[1]:
        q.set_xlabel("$h$ (cm)")
    ax[0].set(xscale="log", xlim=(1, 100), ylim=(-0.04, 1.08), xticks=[1, 2, 5, 10, 20, 50, 100])
    ax[0].xaxis.set_major_formatter(mt.FormatStrFormatter("%g"))
    ax[0].xaxis.set_minor_locator(mt.NullLocator())
    ax[2].legend(loc="lower left", handlelength=2.8)
    return fig


ALL = {
    "fig1_schematic": fig_schematic,
    "fig2_attractor": fig_attractor,
    "fig3_contours": fig_contours,
    "fig4_portraits": fig_portraits,
    "fig5_series": fig_series,
    "fig6_nusselt": fig_nu,
    "fig7_bifurcation": fig_bifurcation,
    "fig8_closure": fig_closure,
    "fig9_share": fig_share,
    "fig10_window": fig_window,
    "fig11_bejan": fig_bejan,
}
if __name__ == "__main__":
    for n, fn in ALL.items():
        fn().savefig(n + ".png", dpi=300)
