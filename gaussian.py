"""Gaussian layer with a phase b z^2/2: dispersion from the action, checked symbolically.

Ansatz psi = sqrt(n) chi_w(z) exp(i theta + i b z^2/2), with n, w, theta, b functions of (x, t).
Averaging the Gross-Pitaevskii Lagrangian over z gives, for a general energy density U(n, w),
  L = -n theta_t - n w^2 b_t/4 - n theta_x^2/2 - n w^2 theta_x b_x/4 - 3 n w^4 b_x^2/32
      - n_x^2/(8 n) - n w_x^2/(4 w^2) - n w^2 b^2/4 - U(n, w).
"""
import sympy as sp

x, t, q, Om, eps = sp.symbols("x t q Omega epsilon")
n0, w0 = sp.symbols("n0 w0", positive=True)
a, j, h = sp.symbols("a j h")          # U_nn, U_nw, U_ww at equilibrium (U_w = 0 there)
nu, s, th, b = sp.symbols("nu s vartheta beta")
E = sp.exp(sp.I * (q * x - Om * t))
n = n0 + eps * nu * E
w = w0 + eps * s * E
theta = eps * th * E          # the uniform phase -mu t drops out of the linear equations
bb = eps * b * E
N, W, TH, B = [sp.Function(k)(x, t) for k in ("N", "W", "TH", "B")]
U = sp.Function("U")(N, W)
L = (-N * TH.diff(t) - N * W**2 * B.diff(t) / 4 - N * TH.diff(x)**2 / 2 - N * W**2 * TH.diff(x) * B.diff(x) / 4
     - 3 * N * W**4 * B.diff(x)**2 / 32 - N.diff(x)**2 / (8 * N) - N * W.diff(x)**2 / (4 * W**2)
     - N * W**2 * B**2 / 4 - U)
from sympy.calculus.euler import euler_equations
eqs = [e.lhs for e in euler_equations(L, [N, W, TH, B], [x, t])]
mu = sp.Symbol("mu")
rows = []
for e in eqs:
    e = e.subs({sp.Derivative(U, N, N): a, sp.Derivative(U, N, W): j, sp.Derivative(U, W, N): j,
                sp.Derivative(U, W, W): h})
    # first derivatives of U: expand around equilibrium, U_n = mu + a dn + j dw, U_w = j dn + h dw
    e = e.subs({sp.Derivative(U, N): mu + a * (N - n0) + j * (W - w0), sp.Derivative(U, W): j * (N - n0) + h * (W - w0)})
    e = e.subs({N: n, W: w, TH: theta, B: bb}).doit()
    lin = sp.simplify(sp.diff(e, eps).subs(eps, 0) / E)
    rows.append([sp.simplify(sp.diff(lin, v)) for v in (nu, s, th, b)])
M = sp.Matrix(rows)
det = sp.factor(sp.simplify(M.det()))
Y = sp.Symbol("Y")  # Omega^2
poly = sp.Poly(sp.numer(sp.together(det.subs(Om, sp.sqrt(Y)))), Y)
print("degree of the determinant in Omega^2:", poly.degree())
# acoustic root as a series in q^2
c2, G4, G6 = sp.symbols("c2 Gamma Gamma6")
ser = c2 * q**2 + G4 * q**4 + G6 * q**6
expr = sp.expand(poly.as_expr().subs(Y, ser))
co = sp.Poly(expr, q).all_coeffs()[::-1]
sol = {}
for k, cf in enumerate(co):
    if cf != 0 and len(sol) < 3:
        unknown = [c2, G4, G6][len(sol)]
        cf = cf.subs(sol)
        r = [v for v in sp.solve(cf, unknown)]
        r = [v for v in r if v != 0] if unknown == c2 else r
        sol[unknown] = sp.simplify(r[0])
print("c^2    =", sp.factor(sol[c2]))
G4s = sp.simplify(sol[G4].subs(c2, sol[c2]))
claim = sp.Rational(1, 4) + n0 * j**2 / h**2 * (n0 / (2 * w0**2) - n0 / 2 * sol[c2])
print("Gamma  - [1/4 + n0 j^2 (f - I c^2)/h^2], f = n0/(2 w0^2), I = n0/2 :", sp.simplify(G4s - claim))
G6s = sol[G6].subs(G4, G4s).subs(c2, sol[c2])
f_, I_ = n0 / (2 * w0**2), n0 / 2
claim6 = n0 * j**2 / h**2 * I_ * (sol[c2] * w0**2 / 4 - G4s) - n0 * j**2 * (f_ - I_ * sol[c2])**2 / h**3
print("Gamma6 - [n0 j^2 I (c^2 w0^2/4 - Gamma)/h^2 - n0 j^2 (f - I c^2)^2/h^3]:", sp.simplify(G6s - claim6))

# Gross-Pitaevskii energy in a harmonic trap, U = n (1/(4 w^2) + w^2/4) + g n^2/(2 sqrt(2 pi) w)
Wv = sp.Symbol("W", positive=True)       # W = w^4 at equilibrium; g n/sqrt(2 pi) = (W - 1)/w
wv = Wv ** sp.Rational(1, 4)
kap = (Wv - 1) / wv**2                   # kappa = g n/(sqrt(2 pi) w)
jv = -kap / (2 * wv)
hv = n0 * (1 + 3 * Wv) / (2 * Wv)
av = kap / n0
c2v = sp.simplify(n0 * (av - jv**2 / hv))
Gam = sp.simplify(sp.Rational(1, 4) + n0 * jv**2 / hv**2 * (n0 / (2 * wv**2) - n0 * c2v / 2))
print("Gross-Pitaevskii: c^2 w^2 =", sp.factor(sp.simplify(c2v * wv**2)))
print("Gamma =", sp.factor(Gam))
num = sp.Poly(sp.numer(sp.together(Gam)), Wv)
print("numerator:", num.as_expr())
roots = [r for r in sp.nroots(num, n=12) if abs(sp.im(r)) < 1e-9 and sp.re(r) > 1]
Ws = sp.re(roots[0])
ws = Ws ** sp.Rational(1, 4)
print("W* =", Ws, " w* =", sp.N(ws, 8), " G* = sqrt(2 pi) (W-1)/w =", sp.N(sp.sqrt(2 * sp.pi) * (Ws - 1) / ws, 8),
      " c*^2 =", sp.N(c2v.subs(Wv, Ws), 8))
G6v = (n0 * jv**2 / hv**2 * (n0 / 2) * (c2v * wv**2 / 4 - Gam) - n0 * jv**2 * (n0 / (2 * wv**2) - n0 * c2v / 2)**2 / hv**3)
print("Gamma6 at W*:", sp.N(G6v.subs(Wv, Ws), 8), "  test model without the b_x terms:",
      sp.N((-n0 * jv**2 * (n0 / (2 * wv**2) - n0 * c2v / 2)**2 / hv**3).subs(Wv, Ws), 8))

# Rational checks for the theorem on Gaussian layers
from fractions import Fraction as Fr
P = lambda W: 5 * W**4 - 45 * W**3 - 11 * W**2 - 7 * W - 6
print("P(9.2555) < 0 < P(9.2556):", P(Fr(92555, 10000)) < 0 < P(Fr(92556, 10000)))
G4 = 1 - (Wv - 1)**2 * (5 * Wv**2 - 8 * Wv - 5) / (3 * Wv + 1)**3
print("4 Gamma - [1 - (W-1)^2 (5W^2-8W-5)/(3W+1)^3] =", sp.simplify(4 * Gam - G4))
Wm = sp.nsolve(sp.diff(G4, Wv), 1.7)
gof = lambda W: sp.N(sp.sqrt(2 * sp.pi) * (W - 1) / W ** sp.Rational(1, 4), 8)
print("maximum: W =", sp.N(Wm, 8), " 4 Gamma =", sp.N(G4.subs(Wv, Wm), 8), " g =", gof(Wm))
W1 = (4 + sp.sqrt(41)) / 5
print("Gamma = 1/4 at W = (4 + sqrt 41)/5 =", sp.N(W1, 8), " g =", gof(W1))
C = (Wv - 1) * (5 * Wv + 3) / (2 * (3 * Wv + 1))
k = (Wv - 1) / (3 * Wv + 1)
G6c = k**2 * sp.sqrt(Wv) / 2 * (C / 4 - Gam - (1 - C)**2 / (3 * Wv + 1))
print("Gamma6 closed form at W*:", sp.N(G6c.subs(Wv, Ws), 8))
