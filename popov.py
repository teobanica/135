"""Variable-width Popov model and exact Gaussian group delays.

Run with Python 3 and mpmath. All computations are floating-point diagnostics.
Widths, momenta and frequencies are in transverse oscillator units. Lengths
entered in micrometers and speeds expressed in mm/s give flight times in ms.
The Gaussian ansatz supplies the kinetic terms. The standing wave enters G.
"""
from dataclasses import dataclass
from mpmath import mp

mp.dps = 40
pi, sqrt, exp, F = mp.pi, mp.sqrt, mp.exp, mp.mpf
lz = F("0.207")
fz = 1800
a0 = F("0.00005291772109")
density = F("12.5")
delta = (pi * lz / 3) ** 2
b = F("0.905") / (pi * mp.e)
unit_speed = lz * 2 * pi * fz / 1000
unit_nK = F("6.62607015e-34") * fz / F("1.380649e-23") * 10**9
area = 4 * pi * lz**2
xb = area * density
path = 15
q6, q3 = (2 * pi * lz / lam for lam in (6, 3))


def root(f, left, right):
    """Refine a sign change on the specified interval."""
    x0, x1 = F(left), F(right)
    assert f(x0) * f(x1) < 0
    return mp.findroot(f, (x0, x1), solver="anderson", maxsteps=100)


def G(w):
    return (w**-2 - mp.expm1(-delta * w**2) / delta) / 4


def Gprime(w):
    return (w * exp(-delta * w**2) - w**-3) / 2


def stationary(A, w):
    """Return x, L, u, mu on the stationary curve parametrized by w."""
    R = 2 * Gprime(w) / (A - 2 / w)
    assert R > 0
    L = mp.lambertw(b * exp(A * w) / (w**2 * R))
    assert L > 1
    u = R * L
    return u * L, L, u, G(w) + u


@dataclass
class Layer:
    A: object
    w: object

    def __post_init__(self):
        A, w = self.A, self.w
        x, L, u, self.mu = stationary(A, w)
        self.x, self.L, self.u = x, L, u
        Gww = ((1 - 2 * delta * w**2) * exp(-delta * w**2) + 3 / w**4) / 2
        Exx = 1 / (L - 1)
        Exw = Gprime(w) - u * (A - 2 / w) / (L - 1)
        Eww = x * Gww - u**2 / w**2 + u**2 * (A - 2 / w)**2 / (L - 1)
        assert Eww > 0
        self.c2 = x * (Exx - Exw**2 / Eww)
        self.k = -x * Exw / (w * Eww)
        self.C = w**2 * self.c2
        self.D = w**4 * Eww / (2 * x)
        self.B = 2 * self.D * self.k**2
        self.J = self.D + self.B + 1 - self.C
        self.gamma = F("0.25") + self.k**2 * (1 - self.C) / 2
        self.gamma6 = self.k**2 * w**2 * (self.C - 1) * self.J / (8 * self.D)

    def verify_equilibrium(self):
        """Compare the static Hessian with derivatives along the stationary curve."""
        W = self.w
        dx = mp.diff(lambda w: stationary(self.A, w)[0], W)
        dmu = mp.diff(lambda w: stationary(self.A, w)[3], W)
        assert abs(self.c2 - self.x * dmu / dx) < F("1e-30")
        assert abs(self.k - self.x / (W * dx)) < F("1e-30")
        assert abs(self.B - W**2 * (self.x / (self.L - 1) - self.c2)) < F("1e-30")

    def phase_data(self, q):
        """Return V = w^2 Omega^2/q^2 and dV/dt, t = w^2 q^2/4."""
        t = (self.w * q)**2 / 4
        p = self.B * (1 - self.C)
        d = self.D + self.J * t
        gap = sqrt(d**2 - 4 * p * t**2)
        y = 2 * p * t / (d + gap) if d >= 0 else (d - gap) / (2 * t)
        dy = (y**2 - self.J * y + p) / gap
        return self.C + t + y, 1 + dy

    def omega(self, q):
        return q * sqrt(self.phase_data(q)[0]) / self.w

    def group(self, q):
        V, dV = self.phase_data(q)
        return (V + (self.w * q)**2 * dV / 4) / (self.w * sqrt(V))


def times(group):
    t6, t3 = [path / (unit_speed * group(q)) for q in (q6, q3)]
    return t6, t3, t6 - t3


def quartic(c2, gamma):
    return times(lambda q: (c2 + 2 * gamma * q**2) / sqrt(c2 + gamma * q**2))


def three_waves(s):
    """Extrapolate the derivative of Omega(sqrt(t))^2/t at t=0."""
    t = q6**2
    Y1, Y2, Y4 = [s.omega(sqrt(v))**2 / v for v in (t, 2 * t, 4 * t)]
    two = (Y4 - Y1) / (3 * t)
    three = (-4 * Y1 + 5 * Y2 - Y4) / (2 * t)
    print("  Y(t), Y(2t), Y(4t)                   %.10f %.10f %.10f" % (Y1, Y2, Y4))
    print("  Gamma, two waves, three waves         %.10f %.10f %.10f" %
          (s.gamma, two, three))


def packet_table(states):
    print("\nGroup flight times over 15 um, in ms. Columns t6, t3, lead.")
    leads = []
    for a, s in states.items():
        for q in (q6, q3):
            assert abs(s.group(q) - mp.diff(s.omega, q)) < F("1e-30")
        full = times(s.group)
        trunc = quartic(s.c2, s.gamma)
        planar = quartic(s.c2, F("0.25"))
        print("%3d  Gaussian acoustic root   %.7f  %.7f  %.7f" % ((a,) + full))
        print("     Quartic truncation       %.7f  %.7f  %.7f" % trunc)
        print("     Planar at fixed c        %.7f  %.7f  %.7f" % planar)
        print("     Extra lead over planar   %.8f ms" % (full[2] - planar[2]))
        low, high = [quartic(f**2 * s.c2, s.gamma)[2] for f in (F("1.02"), F("0.98"))]
        print("     Quartic lead for +2%% and -2%% in c  %.7f  %.7f" % (low, high))
        leads.extend((low, high))
        linear = q3 * sqrt(s.c2)
        print("     3 um excess in Hz, exact and quartic  %.6f  %.6f" %
              ((s.omega(q3) - linear) * fz,
               (q3 * sqrt(s.c2 + s.gamma * q3**2) - linear) * fz))
        print("     3 um frequency %.5f Hz, hbar omega/k_B %.5f nK" %
              (s.omega(q3) * fz, s.omega(q3) * unit_nK))
        if a == 348:
            three_waves(s)
    print("Quartic sensitivity range %.6f to %.6f ms" % (min(leads), max(leads)))


def limit(w, dl):
    """Large A at fixed x/A. Return 4 Gamma and x/A at fixed width w."""
    y = dl * w**2
    v = exp(y) / w**4
    k = (1 - v) / (3 - 2 * y + v)
    C = (1 - v) * (1 - k / 2) / v
    return 1 + 2 * k**2 * (1 - C), w**3 * exp(-y) * (1 - v)


def large_A():
    print("\nLarge A, fixed x/A. Positions of the first cw=1 and Gamma=0.")
    for dl in (F(0), delta):
        w1 = root(lambda w: limit(w, dl)[0] - 1, "1.15", "1.3")
        w0 = root(lambda w: limit(w, dl)[0], "1.5", "1.9")
        print("delta = %.7f   x/A at cw=1 %.7f   x/A at Gamma=0 %.7f" %
              (dl, limit(w1, dl)[1], limit(w0, dl)[1]))


def crossings(A):
    """Find sign changes along the nominal standing-wave branch."""
    print("\nStanding wave at 348 a0, scanning w in steps of 0.001.")
    wc = root(lambda w: Layer(A, w).c2, "5.21", "5.22")
    previous = Layer(A, F("1.02"))
    zeros = []
    for j in range(1021, int(1000 * wc) + 1):
        current = Layer(A, F(j) / 1000)
        assert current.c2 > 0
        if current.gamma * previous.gamma < 0:
            w0 = root(lambda w: Layer(A, w).gamma, previous.w, current.w)
            z = Layer(A, w0)
            z.verify_equilibrium()
            zeros.append(z)
            gas = (348 * a0 / lz)**3 * z.x / (4 * pi**F("1.5") * z.w)
            print("  %s at w=%.9f, x=%.8f, x/A=%.7f, n=%.6f per um^2" %
                  ("down" if current.gamma < 0 else "up", z.w, z.x, z.x / A, z.x / area))
            print("  delta w^2=%.7f, c^2=%.7f, mu=%.8f, gas parameter=%.8g" %
                  (delta * z.w**2, z.c2, z.mu, gas))
        previous = current
    assert len(zeros) == 2  # A check of the scan, not a proof of uniqueness.
    print("  c=0 at w=%.9f, gap in w from last crossing %.9f" % (wc, wc - zeros[-1].w))


def main():
    print("At n = 12.5 per um^2, l_z = 0.207 um, f_z = 1800 Hz.")
    print("x = %.8f, delta = %.8f, b = %.8f, speed unit %.7f mm/s" %
          (xb, delta, b, unit_speed))
    print("q6 = %.8f, q3 = %.8f, oscillator energy in nK = %.6f" % (q6, q3, unit_nK))
    print("a/a0     A        g        w        c^2       C         k       4 Gamma-1  c (mm/s)")
    states = {}
    for a in (328, 348, 368):
        A = sqrt(2 * pi) * lz / (a * a0)
        w = root(lambda v: stationary(A, v)[0] - xb, "1.03", "1.11")
        s = Layer(A, w)
        s.verify_equilibrium()
        states[a] = s
        print("%3d  %8.4f %8.5f %9.6f %9.6f %9.6f %9.6f %10.7f %9.6f" %
              (a, A, sqrt(2 * pi) * xb / A, w, s.c2, s.C, s.k, 4 * s.gamma - 1,
               sqrt(s.c2) * unit_speed))
    print("a/a0     L       upper bound on C    first cw=1 at w       x       x/A     n (per um^2)")
    for a, s in states.items():
        w1 = root(lambda w: Layer(s.A, w).C - 1, "1.15", "1.35")
        x1 = stationary(s.A, w1)[0]
        print("%3d  %8.5f    %9.6f              %9.6f  %9.5f  %8.5f  %9.4f" %
              (a, s.L, 3 * xb * s.w**2 / (2 * s.A * s.w - 3), w1, x1, x1 / s.A, x1 / area))
    print("Mean-field speed sqrt(x/A) in mm/s", [round(float(sqrt(xb / s.A) * unit_speed), 5)
                                                  for s in states.values()])
    s = states[348]
    wvac = root(Gprime, "1", "1.03")
    print("At 348 a0, mu = %.8f, u = %.8f, total %.5f nK, u %.5f nK, mu-G(w_vac) %.5f nK" %
          (s.mu, s.u, s.mu * unit_nK, s.u * unit_nK, (s.mu - G(wvac)) * unit_nK))
    packet_table(states)
    large_A()
    crossings(s.A)


if __name__ == "__main__":
    main()
