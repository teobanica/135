"""Fisher and Wasserstein form of the coefficient, single-mode bounds, and the shape of Gamma(g).

In the paper the coupling is g = 4 pi a_s n l_z; in slab.py it is called G. With rho = phi^2, a dot for
d/dlog n, N(z) the mass below z and sigma^2 = <z^2>,
    Gamma = 1/4 + F/4 - c^2 K,   F = int rhodot^2/rho,   K = int Ndot^2/rho,
    (F/4)(1 - 2c^2/e2) <= Gamma - 1/4 <= F/4 - c^2 sigmadot^2,
and for a harmonic trap sigma^2 = e - E_int/2, 2 sigma sigmadot = (3 E_int - c^2)/2.
"""
import numpy as np
from scipy.optimize import brentq
from slab import grid, state, series


def metrics(r, z, h):
    phi, lam, G = r["phi"], 2 * r["c2"], r["G"]
    chi = np.linalg.solve(r["H2"], phi)
    phidot = (lam * chi - phi) / 2
    rho, rhodot = phi ** 2, 2 * phi * phidot
    F = h * np.sum(4 * phidot ** 2)
    # Ndot at the grid points: trapezoid sums with the first Euler-Maclaurin correction, from the left
    drd = np.gradient(rhodot, h, edge_order=2)
    Nd = h * (np.cumsum(rhodot) - rhodot / 2) - h * h / 12 * drd
    mid = z.size // 2
    Nd[mid:] = -Nd[mid::-1][: z.size - mid]          # Ndot is odd
    ok = rho > 1e-250
    K = h * np.sum(Nd[ok] ** 2 / rho[ok])
    I4 = h * np.sum(phi ** 4)
    Eint = G * I4 / 2
    sig2 = h * np.sum(z * z * rho)
    e = r["mu"] - Eint
    sigdot2 = (3 * Eint - r["c2"]) ** 2 / (16 * sig2)
    m0 = h * phidot @ phidot
    m1 = h * phidot @ (r["H0"] @ phidot)
    return dict(F=F, K=K, Eint=Eint, sig2=sig2, e=e, sigdot2=sigdot2, m0=m0, m1=m1,
                low=0.25 + m0 * (1 - 2 * r["c2"] / r["e2"]), dil=0.25 + m0 - r["c2"] * sigdot2,
                cs=0.25 + m0 * (1 - 2 * r["c2"] * m0 / m1), virial=sig2 - (e - Eint / 2),
                fisher_bound=(2 * Eint - r["c2"]) / (2 * r["e2"]))


if __name__ == "__main__":
    z, h, T = grid(12.0, 0.05)
    print("Identity Gamma = 1/4 + F/4 - c^2 K, virial identity, and the bounds")
    print("     g     Gamma      1/4+F/4-c^2K   F/4       c^2 K     virial     lower      upper(dil)  upper(CS)")
    for G in (0.3, 0.6, 1, 2, 3, 5, 8, 11, 13, 16, 20):
        r = state(G, z, h, T)
        m = metrics(r, z, h)
        print(f"{G:6.2f} {r['Gamma']:10.6f} {0.25 + m['F'] / 4 - r['c2'] * m['K']:12.6f} {m['F'] / 4:9.6f} "
              f"{r['c2'] * m['K']:9.6f} {m['virial']:9.1e} {m['low']:10.6f} {m['dil']:10.6f} {m['cs']:10.6f}")

    f = lambda key: (lambda G: metrics(state(G, z, h, T), z, h)[key])
    print("\nZeros: lower bound %.4f <= g* = %.4f <= dilation bound %.4f (Cauchy-Schwarz bound %.4f)" % (
        brentq(f("low"), 5, 20), brentq(lambda G: state(G, z, h, T)["Gamma"], 5, 20), brentq(f("dil"), 5, 20),
        brentq(f("cs"), 5, 30)))
    print("Gamma = 1/4 again: lower bound (2c^2 = e2) %.4f, Gamma %.4f, dilation bound %.4f" % (
        brentq(lambda G: f("low")(G) - 0.25, 1.5, 5), brentq(lambda G: state(G, z, h, T)["Gamma"] - 0.25, 2, 5),
        brentq(lambda G: f("dil")(G) - 0.25, 1.5, 5)))

    print("\nShape of Gamma: first and second derivative in g by centered differences")
    gam = lambda G: state(G, z, h, T)["Gamma"]
    Gs = [0.1, 0.3, 0.46, 0.6, 1, 1.5, 1.6, 2, 3, 5, 8, 11, 13, 16, 20, 30, 50, 80]
    worst1, worst2 = -1e9, -1e9
    for G in Gs:
        d = 0.02 * G
        a, b, c = gam(G - d), gam(G), gam(G + d)
        d1, d2 = (c - a) / (2 * d), (c - 2 * b + a) / d ** 2
        print(f"g = {G:6.2f}  Gamma = {b:11.6f}  Gamma' = {d1:10.6f}  Gamma'' = {d2:10.6f}")
    fine = np.concatenate([np.arange(1.7, 20, 0.1), np.arange(20, 121, 2.0)])
    vals = np.array([gam(G) for G in fine])
    print("decreasing on the grid from 1.7 to 120:", bool(np.all(np.diff(vals) < 0)),
          "  concave there:", bool(np.all(np.diff(vals[:183], 2) < 0)) and bool(np.all(np.diff(vals[183:], 2) < 0)))
    infl = brentq(lambda G: gam(G * 1.02) - 2 * gam(G) + gam(G * 0.98), 0.2, 1.2)
    print(f"inflection of Gamma near g = {infl:.3f}")

    print("\nThomas-Fermi: Gamma + 4 mu^2/135 against log mu, and the Fisher term")
    zT, hT, TT = grid(18.0, 0.04)
    rows = []
    for G in (30, 60, 120, 250, 500, 800):
        r = state(G, zT, hT, TT)
        m = metrics(r, zT, hT)
        rows.append((np.log(r["mu"]), r["Gamma"] + 4 * r["mu"] ** 2 / 135, m["F"] / 4))
        print(f"g = {G:4d}  mu = {r['mu']:8.4f}  Gamma + 4mu^2/135 = {rows[-1][1]:8.5f}  F/4 = {m['F'] / 4:8.5f}"
              f"  c^2K/mu^2 = {r['c2'] * m['K'] / r['mu'] ** 2:.6f}  K/R^2 = {m['K'] / (2 * r['mu']):.6f}")
    rows = np.array(rows)
    s1 = np.polyfit(rows[2:, 0], rows[2:, 1], 1)
    s2 = np.polyfit(rows[2:, 0], rows[2:, 2], 1)
    print(f"slopes in log mu: Gamma + 4mu^2/135: {s1[0]:.4f},  F/4: {s2[0]:.4f} (1/18 = {1/18:.4f})")

    import sys
    if "--tex" in sys.argv:
        from slab import omega
        print("\nFigure data")
        Gp = np.concatenate([[1e-3], np.arange(0.25, 2, 0.25), np.arange(2, 20.01, 0.5)])
        full, low = [], []
        for G in Gp:
            r = state(G, z, h, T)
            m = metrics(r, z, h)
            full.append(4 * r["Gamma"]); low.append(4 * m["low"])
        print("FULL " + " ".join(f"({a:.3f},{b:.4f})" for a, b in zip(Gp, full)))
        print("LOW " + " ".join(f"({a:.3f},{b:.4f})" for a, b in zip(Gp, low) if a >= 3))
        Ws = np.concatenate([np.linspace(1.0001, 3, 21), np.linspace(3.5, 16, 26)])
        Gg = np.sqrt(2 * np.pi) * (Ws - 1) / Ws ** 0.25
        g4 = 1 - (Ws - 1) ** 2 * (5 * Ws ** 2 - 8 * Ws - 5) / (3 * Ws + 1) ** 3
        print("GAUSS " + " ".join(f"({a:.3f},{b:.4f})" for a, b in zip(Gg, g4) if a <= 20))
        # displacement xi = -Ndot/rho at the zero, against the dilation (sigmadot/sigma) z
        for G in (0.6, 13.0122):
            r = state(G, z, h, T)
            phi = r["phi"]
            chi = np.linalg.solve(r["H2"], phi)
            rhodot = 2 * phi * (r["c2"] * chi - phi / 2)
            rho = phi ** 2
            Nd = h * (np.cumsum(rhodot) - rhodot / 2) - h * h / 12 * np.gradient(rhodot, h, edge_order=2)
            mid = z.size // 2
            xi = -Nd / rho
            m = metrics(r, z, h)
            sl = np.sqrt(m["sigdot2"] / m["sig2"])
            sel = [i for i in range(mid, 0, -4) if z[i] >= -5.01]
            print(f"XI g={G}: slope sigmadot/sigma = {sl:.5f}, sigma = {np.sqrt(m['sig2']):.4f}; " +
                  " ".join(f"({-z[i]:.2f},{-xi[i]:.4f})" for i in sel))
            print(f"RHO g={G}: " + " ".join(f"({-z[i]:.2f},{rho[i]:.4f})" for i in sel))
        qs = np.arange(0.1, 3.01, 0.1)
        for G in (8.0, 13.0122, 18.0):
            r = state(G, z, h, T)
            c = np.sqrt(r["c2"])
            print(f"BRANCH g={G}: " + " ".join(f"({q:.1f},{omega(r, q) / (c * q):.4f})" for q in qs))
