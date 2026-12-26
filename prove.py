"""Continuum verification for the harmonic layer. Python 3.11+, numpy, python-flint.
Floating point only proposes trials. All checks use integers and Arb balls.
"""
import os
import json
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
from math import lcm
from fractions import Fraction as F
import numpy as np
from flint import fmpz_poly as Poly, arb as R, ctx
ctx.prec = 100
if not __debug__:
    raise RuntimeError("Enable assertions")
L, K, N, D = 12, 8, 14, 6
CELLS = L*K//2
S, STR = 2**74, 4*N+1
# Upper bounds inflate products by [-1,1] times the error.
unit = R(0,1)

# Trial stage. Even sinc interpolation on a grid with step 1/(2*K).
zs = np.arange(2*K*L+1)/(2*K)
i = np.arange(len(zs))
def matrices(d):
    k = np.where(d==0,1,d)
    signs = (-1.)**k
    return (np.where(d==0,np.pi**2/6,signs/k**2)*(2*K)**2,
            np.where(d==0,0.,signs/k)*(2*K))
a,b = matrices(i[:,None]-i)
c,d = matrices(i[:,None]+i)
T,Diff = a+c,b+d
T[:,0] *= .5
Diff[:,0] *= .5
weights = np.ones_like(zs)/K
weights[0] /= 2

def solution(mu):
    H = T+np.diag(zs**2/2-mu)
    p = np.sqrt(np.maximum(mu-zs**2/2,0.))+.25*np.exp(-(zs-np.sqrt(2*mu))**2)
    for _ in range(40):
        A = H+np.diag(p*p)
        B = H+np.diag(3*p*p)
        step = np.linalg.solve(B,A@p)
        if max(abs(step))<5e-14:
            break
        p -= step
    w = np.linalg.solve(B,p)
    v = np.linalg.solve(B,2*w-6*p*w*w)
    C = ((weights*p)@p)/(2*((weights*p)@w))
    y = np.linalg.solve(A+np.outer(p,weights*p),C*w-p/2)
    l = np.linalg.solve(B,3*v-18*p*w*v-6*w**3)
    return np.array([p,w,v,y,l]), C

def sample(mus):
    X,C = zip(*(solution(mu) for mu in mus))
    X,C = np.array(X),np.array(C)
    Z = X@Diff.T/K
    edges = np.stack((X[:,:,::4],Z[:,:,::4]),axis=-1)
    edges[:,:,-1,:] = 0
    edges[:,:,0,1] = 0
    a = np.zeros((N+1,len(mus),5,CELLS))
    a[0],a[1] = X[:,:,2::4],Z[:,:,2::4]
    mid = zs[2::4]
    H = np.zeros((N-1,len(mus),CELLS))
    H[0] = mid**2/2-mus[:,None]
    H[1],H[2] = mid/K,.5/K**2
    P2,W2 = np.zeros_like(H),np.zeros_like(H)
    p,w,v,y,l = a.transpose(2,0,1,3)
    PW = np.zeros_like(H)
    for j in range(N-1):
        def conv(f,g):
            return np.sum(f[:j+1]*g[j::-1],axis=0)
        P2[j],W2[j] = conv(p,p),conv(w,w)
        PW[j]=conv(p,w)
        rhs = [conv(H+P2,p), conv(H+3*P2,w)-p[j],
               conv(H+3*P2,v)-2*w[j]+6*conv(W2,p),
               conv(H+P2,y)-C[:,None]*w[j]+p[j]/2,
               conv(H+3*P2,l)-3*v[j]+18*conv(PW,v)+6*conv(W2,w)]
        a[j+2] = (2/(K*K*(j+1)*(j+2)))*np.stack(rhs,axis=1)
    return a.transpose(1,2,3,0), edges,C

def propose(lo,hi):
    nodes = np.cos((np.arange(D+1)+.5)*np.pi/(D+1))
    mus = float((lo+hi)/2)+nodes*float((hi-lo)/2)
    a,ends,c = sample(mus)
    inv = np.linalg.inv(np.vander(nodes,D+1,increasing=True))
    def fit(vals):
        raw = inv@vals.reshape(D+1,-1)
        return np.array([round(x*(S//4))*4 for x in raw.ravel()],dtype=object).reshape(vals.shape)
    a,ends,c = map(fit,(a,ends,c))
    assert all(type(v) is int for q in (a,ends,c) for v in q.flat)
    # Add a cubic matching both value and slope at each end, in integers.
    j = np.arange(N+1)
    for side in (-1,1):
        ev = side**j
        dv = side*j*ev
        e = ends[:,:,:-1] if side==-1 else ends[:,:,1:]
        val,der = e[...,0]-a@ev,e[...,1]-a@dv
        assert np.all(val%4==0) and np.all(der%4==0)
        a[...,:4] += (val//4)[...,None]*np.array([2,3*side,0,-side]) + (der//4)[...,None]*np.array([-side,-1,side,1])
    for side in (-1,1):
        e = ends[:,:,:-1] if side==-1 else ends[:,:,1:]
        assert np.all(a@(side**j)==e[...,0]) and np.all(a@(side*j*side**j)==e[...,1])
    assert np.all(ends[:,:,0,1]==0) and np.all(ends[:,:,-1,:]==0)
    return a,Poly(list(c))

# Save just the four point proposals. These give reproducible tight bounds
# independently of the numerical linear algebra library on the host.
def trials(lo,hi):
    if lo==hi and D==0 and not os.environ.get("RECOMPUTE_POINTS"):
        raw=json.loads(Path(__file__).with_name("points.json").read_text())
        rows,c=raw[str(lo)]
        a=np.array(rows,dtype=object)
        assert all(type(v) is int for v in c)
        C=Poly(c)
    else:
        a,C=propose(lo,hi)
    # Check all dyadic trials independently of their origin.
    assert C.degree()<=D and a.shape==(D+1,5,CELLS,N+1)
    assert all(type(v) is int for v in a.flat)
    j=np.arange(N+1)
    for k in (0,1):
        left=a@((1 if k==0 else -j)*(-1)**j)
        right=a@(np.ones_like(j) if k==0 else j)
        assert np.all(left[:,:,1:]==right[:,:,:-1])
        assert np.all(right[:,:,-1]==0)
        if k==1:
            assert np.all(left[:,:,0]==0)
    return a,C

# Kronecker encoding (s,x) -> (X^57,X); maximum spatial degree 56.
def pack(arr):
    out = [0]*((len(arr)-1)*STR+arr.shape[1])
    for i,r in enumerate(arr):
        out[STR*i:STR*i+len(r)] = r
    return Poly(out)

def sup(P):
    return sum(map(abs,P.coeffs()))

den = lcm(*range(1,STR+1,2))*K
def integral(P,scale):
    assert (S**4)%scale==0
    out = [0]*(P.degree()//STR+1)
    for k,c in enumerate(P.coeffs()):
        i,j = divmod(k,STR)
        if j%2==0:
            out[i] += c*(4*den//(K*(j+1)))
    return Poly(out)*(S**4//scale)

def evaluate(P,s,denom=1):
    v=R(0)
    for a in reversed(P.coeffs()):
        v = v*s+R(a)
    return v/denom

def assembly(lo,hi):
    small=hi<=F(7,8)
    theta=max(0,1-3*((hi+lo)/2-F(1,2))) if small else 0
    theta=round(64*theta)
    assert 0<=theta<=60
    a,C = trials(lo,hi)
    co,hw = int((lo+hi)*S/2),int((hi-lo)*S/2)
    assert co==(lo+hi)*S/2 and hw==(hi-lo)*S/2
    C2 = C.inflate(STR)
    Rs,Mx = [0]*5,[0]*5
    pot,positive = [],[]
    totals = [Poly([]) for _ in range(16)]
    for i in range(CELLS):
        x = i*2+1
        H = Poly([x*x*S//(2*K*K)-co,x*S//(K*K),S//(2*K*K)])-Poly([0,hw]).inflate(STR)
        p,w,v,y,l = polys = [pack(q) for q in a[:,:,i,:].transpose(1,0,2)]
        dd = [pack(q[:,2:]*(np.arange(2,N+1)*np.arange(1,N)*(-K*K//2))) for q in a[:,:,i,:].transpose(1,0,2)]
        pp,ww,pw,yy = p*p,w*w,p*w,y*y
        A = H*S+pp
        B = A+2*pp
        res = [dd[0]*(S*S)+A*p,
               (dd[1]-p)*(S*S)+B*w,
               (dd[2]-2*w)*(S*S)+B*v+6*ww*p,
               dd[3]*(S*S)+p*(S*S//2)+A*y-S*C2*w,
               (dd[4]-3*v)*(S*S)+B*l+18*pw*v+6*ww*w]
        for j in range(5):
            Rs[j] += sup(res[j])**2
            Mx[j] = max(Mx[j],sup(polys[j]))
        shift = Poly([(K*K-x*x),-2*x,-1])*(theta*S*S//(128*K*K))
        for dst,op in [(pot,A),(positive,B+shift)]:
            dst.append(R(op[0]+abs(op[0])-sup(op))/(S*S))
        products = [pp,pw,ww,p*v,w*v,p*y,w*y,v*y,yy,yy*pw,p*l,w*l,v*v,l*y,yy*ww,yy*p*v]
        for j,q in enumerate(products):
            totals[j] += q
    ints = [integral(P,S**(2 if j not in (9,14,15) else 4)) for j,P in enumerate(totals)]
    return ints,C,[(R(t)*4/K).sqrt()/S**3 for t in Rs],[R(t)/S for t in Mx],pot,positive

def bounds(lo,hi):
    ints,C,(r0,r1,r2,r3,r4),(P,W,V,Y,U),pot,pos=assembly(lo,hi)
    den0=den*S**4
    def size(j):
        return (R(sup(ints[j]))/den0).sqrt()
    n,m,y=size(0),size(2),size(8)
    # Positivity of B at P, then contraction on a ball in the source space.
    assert L**2/2-hi>2
    if hi<=F(7,8):
        assert (1-F(60,64))*L**2/2-hi>1
    b=next(R(1)/k for k in [1,2,4,8,16,32,64,128,256] if all(t>R(1)/k for t in pos))
    E=2*r0
    ep=E/b
    ip=2*ep
    d=(2*P+ip)*ip
    assert 3*d<b/2
    beta=b-3*d
    ew=(r1+ep+3*d*m)/beta
    iw=2*ew
    ev=(r2+2*ew+3*d*(R(2*L).sqrt()*V)+6*(ep*W**2+(P+ip)*(2*W+iw)*ew))/beta
    # Lower bound for the second even eigenvalue by a cut on the half line.
    for k in [4,8,16,32,64,128]:
        gap=R(1)/k
        neg=[(gap+d-t).max(0) for t in pot]
        cut=sum(t*(2*i+1) for i,t in enumerate(neg))/(K*sum(neg))
        left=sum(t*(cut-R(2*i)/K).max(0) for i,t in enumerate(neg))*2/K
        right=sum(t*(R(2*i+2)/K-cut).max(0) for i,t in enumerate(neg))*2/K
        if left<.5 and right<.5:
            break
    else:
        raise ArithmeticError("gap")
    # Gram errors over a whole chemical-potential interval.
    eg=ep*(2*n+ep)
    eh=ep*m+(n+ep)*ew
    gmin=(R(ints[0][0]*2-sup(ints[0]))/den0-eg).lower()
    hmin=(R(ints[1][0]*2-sup(ints[1]))/den0-eh).lower()
    assert gmin>0 and hmin>0
    cc=R(sup(C))/S
    ec=(R(sup(S*ints[0]-2*C*ints[1]))/(S*den0)+eg+2*cc*eh)/(2*hmin)
    ey=(r3+d*y+ec*m+(cc+ec)*ew+ep/2)/gap+(R(sup(ints[5]))/den0+ep*y)/gmin.sqrt()
    v=R(2*L).sqrt()*V
    errs=[eg,eh,ew*(2*m+ew),ep*v+(n+ep)*ev,ew*v+(m+ew)*ev,0,
          ew*y+(m+ew)*ey,ev*y+(v+ev)*ey,ey*(2*y+ey),
          (ip*W+(P+ip)*iw)*y**2+(P+ip)*(W+iw)*ey*(2*y+ey)]
    iv=2*ev
    l=R(2*L).sqrt()*U
    el=(r4+3*ev+3*d*l+18*(ep*W*V+(P+ip)*ew*V+(P+ip)*(W+iw)*ev)
        +18*(W+iw)**2*ew)/beta
    errs.extend([ep*l+(n+ep)*el,ew*l+(m+ew)*el,ev*(2*v+ev),el*y+(l+el)*ey,
                 iw*(2*W+iw)*y**2+(W+iw)**2*ey*(2*y+ey),
                 (ip*V+(P+ip)*iv)*y**2+(P+ip)*(V+iv)*ey*(2*y+ey)])
    # Formulas of Lemma 9.3. When requested the last component bounds
    # the majorant for the second derivative, using 3y as a test.
    def at(s,second=False):
        vals=[evaluate(q,s,den0)+unit*t for q,t in zip(ints[:16 if second else 10],errs)]
        g,h,ww,pv,wv,_,wy,vy,yy,pwyy=vals[:10]
        c=g/(2*h)
        dc=1-c*(ww+pv)/h
        gamma=c*c/g*(ww-2*wy)
        deriv=c/g*((2*dc-1)*ww+2*c*wv-2*((3*dc-2)*wy+2*c*vy-2*pwyy+yy))
        data=g,2*c,g*ww/h**2-1,gamma,deriv
        if not second:
            return data
        pl,wl,vv,ly,wwyy,pvyy=vals[10:]
        ddc=((1-2*dc)*(ww+pv)-c*(3*wv+pl))/h
        j=c*wy
        j1=2*((dc-.5)*wy+c*vy)-2*pwyy+yy
        j2=2*(ddc*wy+(2*dc-.5)*vy+c*ly)-2*(wwyy+pvyy)
        j2+=12*((dc-.5)*wy+c*vy-2*pwyy+yy)-18*j
        upper=(((2*dc-1)*(dc-1)+2*c*ddc)*ww+4*(2*dc-1)*c*wv+2*c*c*(vv+wl)
               -2*(ddc-(dc-1)/c)*j-4*(dc-1)*j1-2*c*j2)/g
        return data+(upper,)
    return at, [ep,ew,ev,ey,gap]

def check(lo,hi):
    at,err = bounds(lo,hi)
    concave=lo>=F(17,16) and hi<=F(69,64)
    growing=hi<=F(17,16)
    small=hi<=F(59,16)
    assert small or lo>=F(59,16)
    assert concave or growing or lo>=F(69,64)
    if lo==F(17,16):
        assert at(R(-1))[4]>0
    if hi==F(69,64):
        assert at(R(1))[4]<0 and at(R(1))[3]>0
    if hi==15:
        assert at(R(1))[0]>109
    def visit(i,k):
        n=1<<k
        s=R(2*i+1-n,1)/n
        z=at(s,concave)
        g,a,r,G,Gp=z[:5]
        ok=(z[-1]<0 if concave else Gp>0 if growing else Gp<0)
        if ok and (not small or (a*5<24 and r*4<1)):
            return 1,k
        if k>=20:
            raise ArithmeticError((lo,hi,i,k,z))
        l,j=visit(2*i,k+1)
        m,h=visit(2*i+1,k+1)
        return l+m,max(j,h)
    n,k=visit(0,0)
    print(lo,hi,n,k,*(t.str(2) for t in err),flush=True)
    return n,k

def run():
    global D
    total=depth=count=0
    start=144
    print("mu endpoints | leaves depth | L2 bounds for p,w,v,y | gap")
    for stop,step in [(160,1),(192,2),(224,4),(256,8),(288,4),(928,32),(960,16),(3840,32)]:
        for i in range(start,stop,step):
            n,k=check(F(i,256),F(i+step,256))
            total+=n
            depth=max(depth,k)
            count+=1
        start=stop
    print("Intervals, leaves, maximum depth:",count,total,depth)
    tests()
    print("All checks passed.")

def tests():
    global D
    D=0
    for i,sign in [(368207780,1),(368207790,-1)]:
        mu=F(round(F(i,10**8)*2**32),2**32)
        z=bounds(mu,mu)[0](R(0))
        print("Zero test",mu,z[0],z[3].lower(),z[3].upper())
        assert z[3]*sign>0 and z[0]*10**6>13012182 and z[0]*10**6<13012184
        assert z[3]*sign*10**9>5
        if sign>0:
            assert mu*2**32==15814403732 and z[0]*10**6<13012183
            assert 7<z[3]*10**9<12
        else:
            assert mu*2**32==15814404162 and z[0]*10**6>13012183
            assert -13<z[3]*10**9<-7
    for i,sign in [(1064061,1),(1064062,-1)]:
        mu=F(round(F(i,10**6)*2**32),2**32)
        z=bounds(mu,mu)[0](R(0))
        print("Maximum test",mu,z[0],z[4].lower(),z[4].upper())
        assert z[4]*sign*10**9>5 and z[0]*10**5>158375 and z[0]*10**5<158376
        if sign>0:
            assert mu*2**32==4570107196 and z[0]*10**6<1583751
            assert 14<z[4]*10**9<29
        else:
            assert mu*2**32==4570111491 and 1583753<z[0]*10**6<1583754
            assert -36<z[4]*10**9<-20
    D=2
    for lo,hi,maximum in [(1064061,1064062,True),(36820778,36820779,False)]:
        scale=10**(6 if maximum else 7)
        lo,hi=[F(round(F(i,scale)*2**32),2**32) for i in [lo,hi]]
        g,a,r,G,Gp=bounds(lo,hi)[0](unit)
        if maximum:
            print("Peak height",G.lower(),G.upper())
            assert G*10**5>25307 and G*10**5<25309
        else:
            print("Slope in g and r at crossing",Gp*a/(2*g),r)
            assert Gp*a/(2*g)*10000 > -352 and Gp*a/(2*g)*10000 < -350
            assert 1000*r<249
    print("Point and short interval checks passed.")

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--points"]:
        tests()
    elif not sys.argv[1:]:
        run()
    else:
        raise SystemExit("Use python prove.py or python prove.py --points")
