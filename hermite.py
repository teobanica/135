"""Numerical cross-check of the full harmonic layer in even Hermite bases."""
from math import comb, pi, sqrt
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_hermite
def harmonic_basis(N, width):
    """First N even Hermite states, exact degree for all quartic integrals."""
    y, weights = roots_hermite(4*N)
    x = y/sqrt(2)
    poly = np.empty((2*N,len(x)))
    poly[0] = 1
    poly[1] = sqrt(2)*x
    for j in range(2,2*N):
        poly[j] = sqrt(2/j)*x*poly[j-1]-sqrt(1-1/j)*poly[j-2]
    P = poly[::2]*(weights/(pi*width*sqrt(2)))**.25
    n = 2*np.arange(N)
    diag = (n+.5)*(width**2+width**-2)/2
    mix = np.sqrt((n[:-1]+1)*(n[:-1]+2))*(width**2-width**-2)/4
    H = np.diag(diag)+np.diag(mix,1)+np.diag(mix,-1)
    return H,P,width


def layer(g, basis):
    H, P, width = basis
    N = H.shape[0]
    I = np.eye(N)
    def data(u,mu):
        V = (P*(g*(u@P)**2))@P.T
        A = H+V-mu*I
        return np.r_[A@u,u@u-1],A,A+2*V
    u = I[0].copy()
    w0 = brentq(lambda z:z**4-1-g*z/sqrt(2*pi),1,2+g)
    ratio = (w0**2-width**2)/(w0**2+width**2)
    for i in range(1,N):
        u[i] = u[i-1]*ratio*sqrt((2*i-1)/(2*i))
    u /= np.linalg.norm(u)
    mu = u@H@u+g*np.sum((u@P)**4)
    for _ in range(100):
        res,A,B = data(u,mu)
        if np.linalg.norm(res)<2e-12:
            break
        jac = np.block([[B,-u[:,None]],[2*u[None,:],np.zeros((1,1))]])
        d = np.linalg.solve(jac,-res)
        step = 1
        while np.linalg.norm(data(u+step*d[:-1],mu+step*d[-1])[0])>=np.linalg.norm(res):
            step /= 2
            assert step>1e-10
        u += step*d[:-1]
        mu += step*d[-1]
    assert np.linalg.norm(res)<2e-12
    en,V = np.linalg.eigh(A)
    assert abs(en[0])<2e-11 and abs(V[:,0]@u)>.99999999
    e,V = en[1:],V[:,1:]
    chi = np.linalg.solve(B,u)
    a = 1/(u@chi)
    x = V.T@(a*chi-u)
    L = V.T@B@V
    b = (1-a/e)*x
    G = (1+x@b)/4
    G6 = (a*np.sum((x/e)**2)-4*G*(x@(x/e))-b@np.linalg.solve(L,b))/8
    return dict(G=G, G6=G6, mu=mu, c2=a/2, H=x@x/4, W=x@(x/e)/2,
                e2=e[0], e4=e[1], e6=e[2], e8=e[3], r=x@x)
    
def spectral():
    print("\nIndependent even Hermite calculation")
    for n,w in [(24,1.),(40,.95),(64,.9),(80,1.)]:
        basis = harmonic_basis(n,w)
        f = lambda g: layer(g,basis)
        root = brentq(lambda g:f(g)['G'],10,16,xtol=5e-13)
        r = f(root)
        print("N=%2d, width %.2f  root %.10f  Gamma6 %.10f  slope %.9f" %
            (n,w,root,r['G6'],(f(root+.0001)['G']-f(root-.0001)['G'])/.0002))
    print("At the last numerical root")
    for key,v in r.items():
        print("  %s = %.10g"%(key,v))
    for lo,hi in [(2,3),(18,20)]:
        print("Gamma6 sign change near %.9f"%brentq(lambda g:f(g)['G6'],lo,hi))
    print("g      mu        vH^2-log(mu)/18     Gamma+4mu^2/135-(13/135)log(mu)")
    for g in (30,60,120,250,500,800):
        r = layer(g,harmonic_basis(82,.95))
        m = r['mu']
        print("%3d %10.5f %16.8f %27.8f"%
              (g,m,r['H']-np.log(m)/18,r['G']+4*m*m/135-13*np.log(m)/135))


    print("Gamma6/g^2 at small g and Gamma6/mu^3 at large g")
    print("Weak and strong limits", -sum(comb(2*m,m)/m**3/16**m for m in range(1,40))/(16*pi),-16/8505)
    for n in (64,82):
        basis=harmonic_basis(n,.95)
        for g in (.1,.01,.001,30,60,120,250,500,800):
            r=layer(g,basis)
            print("N=%2d g=%8.3f ratio=% .11f"%(n,g,r['G6']/(g**2 if g<1 else r['mu']**3)))

if __name__=="__main__": spectral()
