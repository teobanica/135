"""Lowest even transverse frequency of the full harmonic layer at zero wave number (Section 12).
Even Hermite basis of hermite.py. Prints the squared frequency, the dilation quotient 3 + 2K/sigma^2,
and the lowest quotient on the complement of the dilation. Numerical, not part of any proof."""
from math import pi, sqrt
import numpy as np
from scipy.optimize import brentq
from hermite import harmonic_basis


def profile(g, basis):
    """Ground state u in the basis, chemical potential, and the matrices of H0 and H2."""
    H, P, width = basis
    N = H.shape[0]
    I = np.eye(N)

    def data(u, mu):
        V = (P*(g*(u@P)**2))@P.T
        A = H+V-mu*I
        return np.r_[A@u, u@u-1], A, A+2*V

    u = I[0].copy()
    w0 = brentq(lambda z: z**4-1-g*z/sqrt(2*pi), 1, 2+g)
    ratio = (w0**2-width**2)/(w0**2+width**2)
    for i in range(1, N):
        u[i] = u[i-1]*ratio*sqrt((2*i-1)/(2*i))
    u /= np.linalg.norm(u)
    mu = u@H@u+g*np.sum((u@P)**4)
    for _ in range(100):
        res, A, B = data(u, mu)
        if np.linalg.norm(res) < 2e-12:
            break
        jac = np.block([[B, -u[:, None]], [2*u[None, :], np.zeros((1, 1))]])
        d = np.linalg.solve(jac, -res)
        step = 1
        while np.linalg.norm(data(u+step*d[:-1], mu+step*d[-1])[0]) >= np.linalg.norm(res):
            step /= 2
            assert step > 1e-10
        u += step*d[:-1]
        mu += step*d[-1]
    assert np.linalg.norm(res) < 2e-12
    return u, mu, A, B


def frequencies(g, basis):
    H, P, width = basis
    N = H.shape[0]
    u, mu, A, B = profile(g, basis)
    en, V = np.linalg.eigh(A)
    assert abs(en[0]) < 2e-11 and abs(V[:, 0]@u) > .99999999
    e, V = en[1:], V[:, 1:]
    E = np.sqrt(e)
    M = E[:, None]*(V.T@B@V)*E[None, :]            # A^(1/2) L A^(1/2) on the even complement
    lam = np.linalg.eigvalsh(M)[0]
    n = 2*np.arange(N)
    off = np.sqrt((n[:-1]+1)*(n[:-1]+2))/2
    Z2 = width**2*(np.diag(n+.5)+np.diag(off, 1)+np.diag(off, -1))   # matrix of z^2
    sigma2 = u@Z2@u
    kinetic = u@H@u-sigma2/2
    dilation = 3+2*kinetic/sigma2
    c = E*(V.T@(Z2@u))                             # the constraint <h,d>_* = 0 reads h perpendicular to (z^2 - sigma^2) phi
    Q = np.linalg.qr(np.c_[c, np.eye(N-1)[:, :N-2]])[0][:, 1:]
    gap = np.linalg.eigvalsh(Q.T@M@Q)[0]
    return mu, lam, dilation, gap


def main():
    for N in (64, 82):
        basis = harmonic_basis(N, .95)
        print("N = %d even states, width 0.95" % N)
        print("     g          mu      Omega_b^2    3+2K/sigma^2   mu^2*difference   complement   mu^2(Omega_b^2-3)/log(mu)")
        for g in (.6, 2., 13.0121828811, 30., 120., 500., 800.):
            mu, lam, dil, gap = frequencies(g, basis)
            assert 3 < lam < dil < 4 and gap > 3+1/16
            print("%9.4f %10.5f %12.8f %12.8f %14.6f %14.5f %14s" %
                  (g, mu, lam, dil, mu**2*(dil-lam), gap, "---" if mu < 2 else "%.6f" % (mu**2*(lam-3)/np.log(mu))))


if __name__ == "__main__":
    main()
