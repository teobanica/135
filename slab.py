"""Lowest Bogoliubov branch of a Gross-Pitaevskii gas in a slab (one harmonic direction).

Units: hbar = m = omega_z = 1. The transverse ground state phi (norm 1) solves
    (-1/2 d^2/dz^2 + z^2/2 + G phi^2) phi = mu phi,      G = 4 pi a_s n l_z,
with n the areal density. The coupling G of the scripts is called g in the paper. Put H0 = -1/2 d^2 + z^2/2 + G phi^2 - mu and H2 = H0 + 2 G phi^2.
For in-plane wave number q the branch starting at zero is
    Omega^2 = c^2 q^2 + Gamma q^4 + Gamma6 q^6 + ...
    c^2 = 1/(2 <phi|chi>),   chi = H2^{-1} phi,   response = 2 c^2 chi - phi,
    Gamma = (1 + <response|(1 - 2 c^2 H0^{-1})|response>)/4.
The script checks this formula against the Bogoliubov matrix, against the weak coupling
and Thomas-Fermi limits, and locates the zero of Gamma.
"""
from math import comb
import numpy as np
from scipy.linalg import cholesky, svdvals
from scipy.optimize import brentq


def grid(L, h):
    """Uniform grid with the sinc (Colbert-Miller) kinetic matrix."""
    n = int(round(L / h))
    z = h * np.arange(-n, n + 1)
    d = np.subtract.outer(np.arange(z.size), np.arange(z.size))
    with np.errstate(divide="ignore"):
        T = np.where(d == 0, np.pi ** 2 / 3, 2.0 * (-1.0) ** d / d.astype(float) ** 2) / (2 * h * h)
    return z, h, T


def ground(G, z, h, T):
    """Newton iteration from the variational Gaussian (width w^4 - 1 = G w/sqrt(2 pi))."""
    V = z * z / 2
    w = brentq(lambda w: w ** 4 - 1 - G * w / np.sqrt(2 * np.pi), 1, 2 + G)
    phi = np.exp(-z * z / (2 * w * w)) / (np.pi ** 0.25 * np.sqrt(w))
    mu = h * phi @ ((T + np.diag(V + G * phi ** 2)) @ phi)
    res = lambda p, m: np.append((T + np.diag(V + G * p ** 2 - m)) @ p, h * p @ p - 1)
    for _ in range(400):
        F = res(phi, mu)
        J = np.zeros((z.size + 1, z.size + 1))
        J[:-1, :-1] = T + np.diag(V + 3 * G * phi ** 2 - mu)
        J[:-1, -1] = -phi
        J[-1, :-1] = 2 * h * phi
        step = np.linalg.solve(J, -F)
        t = 1.0
        while np.linalg.norm(res(phi + t * step[:-1], mu + t * step[-1])) > np.linalg.norm(F) and t > 1e-4:
            t /= 2
        phi = phi + t * step[:-1]
        mu += t * step[-1]
        if np.max(np.abs(step)) < 1e-12:
            break
    low = np.linalg.eigvalsh(T + np.diag(V + G * phi ** 2 - mu))[0]
    assert abs(low) < 1e-8 and phi.min() > -1e-8, (G, low, phi.min())
    return phi, mu


def state(G, z, h, T):
    phi, mu = ground(G, z, h, T)
    H0 = T + np.diag(z * z / 2 + G * phi ** 2 - mu)
    H2 = H0 + np.diag(2 * G * phi ** 2)
    chi = np.linalg.solve(H2, phi)
    lam = 1 / (h * phi @ chi)
    response = lam * chi - phi
    e, v = np.linalg.eigh(H0)
    amp = np.sqrt(h) * (v.T @ response)
    keep = np.abs(amp) > 1e-9 * np.max(np.abs(amp))
    keep[0] = False
    terms = amp[keep] ** 2 * (1 - lam / e[keep])
    return dict(G=G, mu=mu, c2=lam / 2, Gamma=(1 + terms.sum()) / 4, phi=phi, e2=e[keep][0],
                first=terms[0], rest=terms[1:].sum(), H0=H0, H2=H2, e=e, v=v,
                width=1 / (np.sqrt(2 * np.pi) * h * np.sum(phi ** 4)))


def series(r, h, order=3):
    """Coefficients l_k of Omega^2 = sum_k l_k (q^2/2)^(k+1), by perturbation theory.

    With A = H0, B = H2 and g = phi + eps g_1 + ..., (B + eps)(A + eps) g = eps l g.
    """
    phi, H0, H2, e, v = r["phi"], r["H0"], r["H2"], r["e"], r["v"]
    Binv = lambda f: np.linalg.solve(H2, f)

    def Apinv(f):
        a = v.T @ f
        a[0] = 0
        a[1:] /= e[1:]
        return v @ a

    dot = lambda f, g: h * f @ g
    chi = Binv(phi)
    g, lam = [phi], []
    for k in range(1, order + 1):
        prev2 = g[k - 2] if k >= 2 else 0 * phi
        known = -Binv(H0 @ g[k - 1]) - g[k - 1] - Binv(prev2)
        for i in range(k - 1):
            known = known + lam[i] * Binv(g[k - 1 - i])
        lam.append(-dot(phi, known) / dot(phi, chi))
        g.append(Apinv(known + lam[k - 1] * chi))
    return lam


def omega(r, q):
    """Lowest Bogoliubov frequency: smallest singular value of R L, R^T R = H2 + eps, L L^T = H0 + eps."""
    eps = q * q / 2
    I = np.eye(r["H0"].shape[0])
    R = cholesky(r["H2"] + eps * I, lower=False)
    L = cholesky(r["H0"] + eps * I, lower=True)
    return svdvals(R @ L)[-1]


if __name__ == "__main__":
    z, h, T = grid(12.0, 0.06)
    print("Check 1. Series from the formula against the Bogoliubov matrix at q = 0.05, 0.2")
    print("      G        mu        c^2       Gamma      Gamma6    error(0.05)  error(0.2)")
    for G in (0.6, 3.0, 13.0, 20.0):
        r = state(G, z, h, T)
        l = series(r, h)
        assert abs(l[1] / 4 - r["Gamma"]) < 1e-9
        err = []
        for q in (0.05, 0.2):
            ser = l[0] * q ** 2 / 2 + l[1] * q ** 4 / 4 + l[2] * q ** 6 / 8
            err.append(omega(r, q) ** 2 - ser)
        print(f"{G:7.2f} {r['mu']:9.5f} {r['c2']:10.6f} {l[1] / 4:11.8f} {l[2] / 8:10.6f} {err[0]:11.1e} {err[1]:11.1e}")

    print("\nCheck 2. Weak coupling: (Gamma - 1/4)/G^2 -> S/(8 pi), S = sum binom(2m,m)/(m^2 16^m)")
    S = sum(comb(2 * m, m) / (m * m * 16.0 ** m) for m in range(1, 60))
    from mpmath import polylog, log, sqrt
    closed = 2 * polylog(2, (2 - sqrt(3)) / 4) - log(8 - 4 * sqrt(3)) ** 2
    print(f"S = {S:.12f},  2 Li2((2 - sqrt 3)/4) - log^2(8 - 4 sqrt 3) = {float(closed):.12f}")
    for G in (0.2, 0.1, 0.05, 0.025):
        print(f"G = {G:6.3f}   {(state(G, z, h, T)['Gamma'] - 0.25) / G ** 2:.6f}")
    print(f"limit        {S / (8 * np.pi):.6f}")

    print("\nCheck 2b. response = 2 d(phi)/d(log n): largest difference with a centered difference quotient")
    for G in (0.6, 5.0, 13.0):
        r = state(G, z, h, T)
        chi = np.linalg.solve(r["H2"], r["phi"])
        response = 2 * r["c2"] * chi - r["phi"]
        dG = 1e-4 * G
        fd = 2 * G * (ground(G + dG, z, h, T)[0] - ground(G - dG, z, h, T)[0]) / (2 * dG)
        print(f"G = {G:5.2f}   {np.max(np.abs(response - fd)):.1e}")

    print("\nCheck 3. Thomas-Fermi: c^2/mu -> 2/3 and Gamma/mu^2 -> -4/135 = %.6f" % (-4 / 135))
    zT, hT, TT = grid(16.0, 0.04)
    for G in (20, 60, 150, 300, 500):
        r = state(G, zT, hT, TT)
        print(f"G = {G:4d}  mu = {r['mu']:8.4f}  c^2/mu = {r['c2'] / r['mu']:.5f}  Gamma/mu^2 = {r['Gamma'] / r['mu'] ** 2:.6f}")

    print("\nThe zero of Gamma")
    Gs = brentq(lambda G: state(G, z, h, T)["Gamma"], 5, 30, xtol=1e-11)
    r = state(Gs, z, h, T)
    l = series(r, h)
    print(f"G* = {Gs:.6f}  mu* = {r['mu']:.5f}  c*^2 = {r['c2']:.5f}  e2 = {r['e2']:.5f}  contact width = {r['width']:.4f}")
    print(f"at G*: Gamma6 = {l[2] / 8:.6f},  dGamma/dG = {(state(Gs + 1e-3, z, h, T)['Gamma'] - state(Gs - 1e-3, z, h, T)['Gamma']) / 2e-3:.6f}")
    for hh, LL in ((0.08, 12.0), (0.05, 12.0), (0.06, 15.0)):
        zz, h2, T2 = grid(LL, hh)
        print(f"   h = {hh}, L = {LL}:  G* = {brentq(lambda G: state(G, zz, h2, T2)['Gamma'], 5, 30, xtol=1e-11):.6f}")
    G1 = brentq(lambda G: (lambda s: 2 * s["c2"] - s["e2"])(state(G, z, h, T)), 0.5, 12)
    r1 = state(G1, z, h, T)
    print(f"2 c^2 = e2 at G1 = {G1:.5f}: mu = {r1['mu']:.5f}, c^2 = {r1['c2']:.5f}, 4 Gamma - 1 = {4 * r1['Gamma'] - 1:.2e}")
    Gm = brentq(lambda G: state(G + 1e-4, z, h, T)["Gamma"] - state(G - 1e-4, z, h, T)["Gamma"], 0.8, 2.4)
    print(f"maximum of Gamma: {state(Gm, z, h, T)['Gamma']:.6f} at G = {Gm:.4f}")

    print("\nTable. 4 Gamma = 1 + (lowest even mode of H0) + (all higher modes)")
    print("     G       mu      c^2       e2     4 Gamma    lowest      higher    Gamma6")
    for G in (0.1, 0.3, 0.6, 1, 2, 3, 4, 6, 8, 10, 12, 13, 14, 16, 20, 30):
        r = state(G, z, h, T)
        print(f"{G:6.2f} {r['mu']:8.4f} {r['c2']:8.5f} {r['e2']:8.5f} {4 * r['Gamma']:10.6f} {r['first']:10.6f} {r['rest']:10.6f} {series(r, h)[2] / 8:9.5f}")

    print("\nPhase velocities in Section 8")
    for G,stop in [(8.,14),(Gs,18),(18.,20)]:
        r = state(G, z, h, T)
        c = np.sqrt(r["c2"])
        qs = np.arange(1,stop+1)/10
        ratio = np.array([omega(r, q) / (c * q) for q in qs])
        print(f"G = {G:.8f}")
        print("(0,1)", " ".join(f"({q:.1f},{value:.4f})" for q,value in zip(qs,ratio)))
        if G==18:
            from scipy.optimize import minimize_scalar
            minimum=minimize_scalar(lambda q: omega(r,q)/(c*q),bounds=(.8,1.6),method='bounded')
            print("Local minimum near q=%.6f, ratio=%.6f"%(minimum.x,minimum.fun))

    Gp = np.concatenate([np.arange(0, 2, 0.25), np.arange(2, 20.01, 0.5)])
    Gp[0] = 1e-3
    import sys
    if "--tex" in sys.argv:
        print("\nCoordinates (G, 4 Gamma): full profile, then Gaussian model")
        print(" ".join(f"({G:.3f},{4 * state(G, z, h, T)['Gamma']:.4f})" for G in Gp))
        Ws = np.concatenate([np.linspace(1.0001, 3, 21), np.linspace(3.5, 16, 26)])
        Gg = np.sqrt(2 * np.pi) * (Ws - 1) / Ws ** 0.25
        g4 = -(5 * Ws ** 4 - 45 * Ws ** 3 - 11 * Ws ** 2 - 7 * Ws - 6) / (3 * Ws + 1) ** 3
        print(" ".join(f"({a:.3f},{b:.4f})" for a, b in zip(Gg, g4) if a <= 20))
