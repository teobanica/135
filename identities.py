"""Supplementary exact algebra for Sections 9, 10 and 11."""
import sympy as sp

if not __debug__:
    raise RuntimeError("Enable assertions")

# Derivatives in the chemical potential. Use g' = g/C.
mu=sp.Symbol("mu")
C,g,M,J = [sp.Function(name)(mu) for name in ("C","g","M","J")]
dc,ddc=sp.diff(C,mu),sp.diff(C,mu,2)
dm,ddm=sp.diff(M,mu),sp.diff(M,mu,2)
dj,ddj=sp.diff(J,mu),sp.diff(J,mu,2)
gamma=(C*C*M-2*C*J)/g
num1=(2*dc-1)*C*M+C**2*dm-2*(dc-1)*J-2*C*dj
num2=(((2*dc-1)*(dc-1)+2*C*ddc)*M+2*(2*dc-1)*C*dm+C**2*ddm
      -2*(ddc-(dc-1)/C)*J-4*(dc-1)*dj-2*C*ddj)
for expr,ref in [(g*sp.diff(gamma,mu),num1),(g*sp.diff(num1/g,mu),num2)]:
    assert sp.simplify(expr.subs(sp.diff(g,mu),g/C)-ref)==0
print("Section 9. Derivatives of Gamma verified.")

p,t,a=sp.symbols('p t a')
m=(p+189/p)/64
d=1-a/(p+t)
B=5*m+4*(p-a)-2*(1-a/p)
C=(5*p-a)*m+2*(a*m-(p-a)**2)/p
test=((2+t)*m*d/(m+t*d)-2*(1-a/p)+4*t)*(p+t)*(m+t*d)/t
assert sp.factor(test-4*t**2-B*t-C)==0
edge=sp.Rational(24,5)
assert sp.factor(B.subs(a,edge)-(261*p/64+7797/(320*p)-sp.Rational(106,5)))==0
assert 4*sp.Rational(261,64)*sp.Rational(7797,320)>sp.Rational(199,10)**2
assert sp.factor(p**2*(C.subs(a,edge)-sp.Rational(1,8))-(
    (p-1)**2*(5*p**2/64-307*p/160+sp.Rational(1203,40))
    +1451*(p-1)/800+sp.Rational(71,800)))==0
for polynomial,var in [(C.subs(a,0)-sp.Rational(1,8),p),
    (5*p**2/64-307*p/160+sp.Rational(1203,40)-18,p),
    (18*p**2+1451*p/800+sp.Rational(71,800),p),
    (4*t**2-13*t/10+sp.Rational(1,8),t)]:
    poly=sp.Poly(sp.cancel(polynomial),var)
    assert poly.degree()==2 and poly.LC()>0 and poly.discriminant()<0
print("Section 10. Scalar comparison and endpoint inequalities verified.")

K,Z,I,T=sp.symbols("K Z I T")
sol=sp.solve([K-1+Z+2*I-2*T,3*K-5*Z-3*I+6*T],[Z,I])
assert sp.expand(7*sol[Z]-9*K+3-6*T)==0
Q=sp.Rational
assert Q(2,27)*(Q(3,35)-Q(1,25))+Q(4,135)*Q(2,45)-Q(4,81)*Q(2,15)==-Q(16,8505)
print("Section 11. Moment identity and sixth-order constant verified.")
