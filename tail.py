"""Thomas-Fermi limit of the gap of H0 and a bound for large coupling.

In the Thomas-Fermi limit the eigenvalues of H0 are e_j = nu_j/(4 mu), where -((1-u^2) h')' = nu (1-u^2) h
on (-1, 1). For a harmonic trap
    Gamma <= B(g) = 1/4 + (2 E_int - c^2)/(2 e2) - c^2 (3 E_int - c^2)^2/(16 sigma^2),
and B/mu^2 -> 4/(15 nu_2) - 4/135 < 0.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigh
from numpy.polynomial import legendre as Lg
from slab import grid, state
from bounds import metrics

n = 40
x, w = Lg.leggauss(120)
P = np.array([Lg.legval(x, np.eye(n)[k]) for k in range(n)])
dP = np.array([Lg.legval(x, Lg.legder(np.eye(n)[k])) for k in range(n)])
A = (dP * (w * (1 - x * x))) @ dP.T
B = (P * (w * (1 - x * x))) @ P.T
nu = eigh(A, B, eigvals_only=True)
print("nu_j:", np.round(nu[:6], 5))
print("Thomas-Fermi value of the bound: 4/(15 nu_2) - 4/135 =", 4 / (15 * nu[2]) - 4 / 135)

z, h, T = grid(16.0, 0.05)
def Bfun(G):
    r = state(G, z, h, T)
    m = metrics(r, z, h)
    return 0.25 + m["fisher_bound"] - r["c2"] * m["sigdot2"], r, m
for G in (5, 10, 13, 20, 30, 50, 100, 200):
    val, r, m = Bfun(G)
    print(f"g = {G:5.1f}  mu = {r['mu']:7.3f}  e2*mu = {r['e2']*r['mu']:7.4f}  Fisher term {m['m0']:.4f} <= {m['fisher_bound']:.4f}"
          f"  bound B = {val:9.4f}  B/mu^2 = {val/r['mu']**2:8.5f}  Gamma = {r['Gamma']:9.4f}")
print("B(g) = 0 at g =", brentq(lambda G: Bfun(G)[0], 13, 200))
