"""Same formula with 2 confined directions (cigar), as a check against known results.

Units: hbar = m = omega_perp = 1, coupling Gc = 4 pi a_s n_1 with n_1 the line density.
Basis: 2D oscillator states with zero angular momentum, L_n(r^2) exp(-r^2/2)/sqrt(pi).
Known: Thomas-Fermi hydrodynamics gives Omega^2 = (mu/2) q^2 (1 - mu q^2/24), so Gamma/mu^2 -> -1/48.
The Gaussian model of Kamchatnov and Shchesnovich changes sign at a_s n_1 = 3.91.
"""
import numpy as np
from scipy.special import roots_laguerre, eval_laguerre
from scipy.optimize import brentq


class Cigar:
    def __init__(self, N):
        self.N = N
        s, w = roots_laguerre(2 * N + 2)
        self.P = np.array([eval_laguerre(n, s / 2) for n in range(N)])
        self.w = w
        self.E = 2.0 * np.arange(N) + 1

    def U(self, c, Gc):
        F2 = (c @ self.P) ** 2
        return Gc / (2 * np.pi) * (self.P * (self.w * F2)) @ self.P.T

    def ground(self, Gc):
        sig2 = np.sqrt(1 + Gc / (2 * np.pi))
        p = (1 + 1 / sig2) / 2
        c = ((p - 1) / p) ** np.arange(self.N) / (np.sqrt(sig2) * p)
        c /= np.linalg.norm(c)
        mu = c @ (self.E * c + self.U(c, Gc) @ c)
        for _ in range(300):
            U = self.U(c, Gc)
            F = np.append(self.E * c + U @ c - mu * c, c @ c - 1)
            J = np.zeros((self.N + 1, self.N + 1))
            J[:-1, :-1] = np.diag(self.E - mu) + 3 * U
            J[:-1, -1] = -c
            J[-1, :-1] = 2 * c
            step = np.linalg.solve(J, -F)
            t = 1.0
            def norm(t):
                cc, mm = c + t * step[:-1], mu + t * step[-1]
                return np.linalg.norm(np.append(self.E * cc + self.U(cc, Gc) @ cc - mm * cc, cc @ cc - 1))
            while norm(t) > np.linalg.norm(F) and t > 1e-4:
                t /= 2
            c, mu = c + t * step[:-1], mu + t * step[-1]
            if np.max(np.abs(step)) < 1e-12:
                break
        return c, mu

    def state(self, Gc):
        c, mu = self.ground(Gc)
        U = self.U(c, Gc)
        H0 = np.diag(self.E - mu) + U
        H2 = H0 + 2 * U
        chi = np.linalg.solve(H2, c)
        lam = 1 / (c @ chi)
        response = lam * chi - c
        e, v = np.linalg.eigh(H0)
        assert abs(e[0]) < 1e-8, e[0]
        a = v.T @ response
        return dict(mu=mu, c2=lam / 2, Gamma=(1 + np.sum(a[1:] ** 2 * (1 - lam / e[1:]))) / 4)


if __name__ == "__main__":
    cg = Cigar(60)
    print("Weak coupling and crossover (an1 = a_s n_1)")
    for an in (0.05, 0.25, 1, 2, 3, 4, 5, 6):
        r = cg.state(4 * np.pi * an)
        ks = (1 + an ** 2 * (1 - 3 * an ** 2) / (1 + 2 * an) ** 3) / 4
        print(f"an1 = {an:5.2f}  mu = {r['mu']:7.4f}  c^2 = {r['c2']:7.4f}  Gamma = {r['Gamma']:9.5f}   Gaussian model = {ks:9.5f}")
    for N in (40, 60, 80):
        c2 = Cigar(N)
        root = brentq(lambda an: c2.state(4 * np.pi * an)["Gamma"], 2, 8, xtol=1e-10)
        print(f"N = {N}: zero of Gamma at a_s n_1 = {root:.5f}, mu = {c2.state(4 * np.pi * root)['mu']:.5f}")
    print("Gaussian model zero:", brentq(lambda g: 1 + g * g * (1 - 3 * g * g) / (1 + 2 * g) ** 3, 1, 8))
    print("Thomas-Fermi: Gamma/mu^2 -> -1/48 = %.6f, c^2/mu -> 1/2" % (-1 / 48))
    big = Cigar(140)
    for an in (10, 30, 60, 100):
        r = big.state(4 * np.pi * an)
        print(f"an1 = {an:4d}  mu = {r['mu']:8.4f}  c^2/mu = {r['c2'] / r['mu']:.5f}  Gamma/mu^2 = {r['Gamma'] / r['mu'] ** 2:.6f}")
