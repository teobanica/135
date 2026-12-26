"""Rational checks for the harmonic barrier and the large-g bound."""
from fractions import Fraction as F
from math import comb, pi, sqrt
if not __debug__: raise RuntimeError("Enable assertions")

def bernstein(poly, degree, j, parts=4):
    # Bernstein coefficients of P((j+v)/parts) on 0 <= v <= 1
    monomial = [sum(F(c) * F(comb(n,i) * j**(n-i), parts**n)
                    for n,c in poly.items() if n >= i) for i in range(degree+1)]
    return [sum(monomial[i]*F(comb(k,i),comb(degree,i)) for i in range(k+1))
            for k in range(degree+1)]


def certificate():
    print("Exact rational subsolution checks")
    for a in (F(0), F(1,9)):
        r = F(4,3)
        # p = 2 y^3 - 1, s^2 = (3/4)y^8. Multiply by (p+1)^2.
        poly = {0:(1+2*a)*r*(r-1), 3:-4*a*r*(r-1)-2*a*r, 6:-8, 9:16, 14:-6}
        mins = [min(bernstein(poly,14,j)) for j in range(4)]
        print("alpha =",a,"minima by quarter:", *mins)
        assert min(mins)>F(1,600)
    assert F(27,1)*F(13,25)**5 > 1   # 3^(-3/5) < 13/25
    assert F(2823,100)**3 < 150**2
    b = F(643,1000)
    assert F(25066,10000)**2 < 2*F(314159,100000)  # pi > 3.14159
    d = b*b/4 + 1/(3*F(25066,10000)*b) + 1/(4*b*b*F(2823,100)**2) - F(3,10)
    assert d < F(11,1000)
    m = F(1368,100)
    assert F(485,1000)*F(2823,100)>m and (2*m)**2>9**3
    k = F(227,10000)
    assert F(11,485)<k
    width = (F(2,15)-F(22,45)*k)**2/(F(2,5)+F(6,5)*k)
    assert width>F(349,10000)
    assert (F(7,10)*m*F(349,10000))**3*(2*m)>1
    print("Barrier, kinetic bound, and final strict inequality passed.")


if __name__=="__main__": certificate()
