"""Finite-tree checks for Escape, speed and dimension. Python 3.11+, standard library.
All identities checked with Fraction are exact. Contour integrals are diagnostic.
Run with python -I -B check.py. No inputs, network or writes are needed.
"""
from fractions import Fraction as Q
from math import comb, pi, sin
from cmath import exp
import json

def divide(a, b):
    out = []
    for j, x in enumerate(a):
        out.append((x - sum(b[h]*out[j-h] for h in range(1, j+1))) / b[0])
    return out

def jets(degrees, bias, x, j):
    # Upward recursion in the truncated ring at bias.
    z = [bias, Q(1)] + [Q(0)]*(j-1)
    v = [x] + [Q(0)]*j
    for d in degrees[::-1]:
        s = [d*y for y in v]
        v = divide(s, [a+b for a,b in zip(z,s)])
    return v

def explicit(degrees, bias, x, j):
    # Expand the reciprocal by the binomial theorem, then compare inverses.
    z = [Q(0)]*(j+1)
    den = 1
    for i in range(len(degrees)+1):
        weight = (1/x if i==len(degrees) else Q(1)) / den
        for r in range(min(i,j)+1):
            z[r] += weight*comb(i,r)*bias**(i-r)
        if i<len(degrees):
            den *= degrees[i]
    return z

def check_jets():
    tests = 0
    for t in range(1,14):
        for degrees,bias in [([1]*t,Q(1)),([2]*t,Q(2)),(([1,4]*t)[:t],Q(2)),
                             (([2,3,2,5]*t)[:t],Q(13,5))]:
            for x in [Q(1),Q(5,8),Q(1,11)]:
                b = jets(degrees,bias,x,14)
                f = explicit(degrees,bias,x,14)
                for j in range(15):
                    assert sum(b[i]*f[j-i] for i in range(j+1)) == int(j==0)
                    tests += 1
    return tests

def circle(n, degreecase, count, radius=8.5):
    # Constant terminal escape 2/3. Compare telescoping formulas with direct
    # recursion round the circle. For [1,4] at bias 2 the mean weight is 3/2.
    assert n%2==0
    x = 2/3
    mu = 1.5 if degreecase=='alternating' else 1
    acc = 0j
    err = 0
    for t in range(count):
        w = radius*exp(2j*pi*t/count)
        v = 1+w/n
        f = v**n/x + (v**n-1)/(v*v-1)*(1+(2 if degreecase=='alternating' else 1)*v)
        y = x
        for _ in range(n//2):
            if degreecase=='alternating':
                y = 4*y/(2*v+4*y)
                y = y/(2*v+y)
            else:
                y = y/(v+y)
                y = y/(v+y)
        err = max(err, abs(n*(y-1/f)))
        acc += w*w*n/f
    return acc/count, err, -8*pi*pi/mu

def contours():
    rows=[]
    for kind in ('path','alternating'):
        for n in (16,32,64,128,256,512,1024):
            a,e,t = circle(n,kind,256)
            b,f,_ = circle(n,kind,512)
            assert abs(a-b)<1e-7 and abs(b.imag)<1e-9
            assert max(e,f)<1e-7
            rows.append([kind,n,round(b.real,9),round(t,9),round(abs(b.real-t),9),
                         '%.3g'%abs(a-b),'%.3g'%max(e,f)])
    return rows

def terraces():
    # Exact common terminal x=1/2. Lower bias 3/2, upper bias 2.
    rows=[]
    for n in (4,8,12,16,24,32,48,64):
        # log(4/2)/log(2) < 3/2 < log(4/(3/2))/log(3/2)
        deg=[4]*n+[1]*(3*n//2)
        vals=[1/explicit(deg,b,Q(1,2),0)[0] for b in (Q(3,2),Q(2))]
        assert vals[0]>vals[1] and vals[0]<Q(5,8)
        rows.append([n,*[round(float(x),10) for x in vals],round(float(vals[0]-vals[1]),10)])
    return rows

def pole_coeffs():
    # A wired chain at its critical bias. Real coefficients and the exact
    # distances from 1 to the nearest pair of poles give independent tests.
    out=[]
    for n in (8,16,32,64,128,256):
        f = [Q(comb(n+1,j+1)) for j in range(97)]
        b = divide([Q(1)]+[Q(0)]*96,f)
        for j in (16,32,64,96):
            # residues of (z-1)/(z^(n+1)-1) at all roots except one
            observed = float(b[j]/Q(n+1)**j)
            total = 0j
            for h in range(1,n+1):
                z = exp(2j*pi*h/(n+1))
                total -= z/((n+1)*((z-1)*(n+1))**j)
            assert abs(total.real-observed)<max(abs(observed), (2*pi)**(-j)/(n+1))*3e-9
            assert abs(total.imag)<1e-9*max(abs(observed),(2*pi)**(-j)/(n+1))
        out.append([n,round(2*(n+1)*sin(pi/(n+1)),9),round((abs(float(b[96]))**(1/96))/(n+1),9)])
    return out

def clipped():
    # Deterministic inequalities for all finite grid inputs including cases
    # where the naive denominator is nonpositive. They illustrate the proof.
    lo,hi = Q(2),Q(3)
    q,eta = Q(3,4), Q(1,8)
    t0,t1,delta = Q(1,10),Q(101,1000),Q(1,10000)
    r = Q(1,10000)
    tau = t1+delta/eta
    assert hi*(tau-t0)+(1+t0)*r<=t0*(1-tau)*eta
    total=0
    for lam in [lo,Q(5,2),hi]:
        for d in (1,2,4,16,256,4096,65536):
            for s in [Q(d,2**j) for j in range(20)]:
                for mul in [Q(0),Q(1,2),Q(9,10),Q(1)]:
                    e=mul*(t1*s+d*delta)
                    b=s/(lam+s)
                    D=t1*b+delta
                    if lam+s>r+e:
                        D=min(D,(lam*e+r*s)/((lam+s)*(lam+s-r-e)))
                    for t in (t0,(t0+t1)/2,t1):
                        # sum of positive parts is at least the positive part of the sum
                        assert max(0,D-(t+2*r)*b)<=q*max(0,e-t*s)
                        assert D<=t*b or s<eta*d
                        total+=1
    return total

def main():
    if not __debug__:
        raise RuntimeError("Use Python without optimization so the checks run.")
    print(json.dumps({'exact_coefficient_comparisons':check_jets(),
       'exact_perturbation_checks':clipped(),
       'terrace_columns':['n','low','high','difference'],'terraces':terraces(),
       'contour_columns':['prefix','n','integral','limit','absolute_error','quadrature_change','recursion_error'],
       'contours':contours(),'path_columns':['n','scaled_nearest_pole','scaled_order_96_root'],
       'path':pole_coeffs()},indent=2))

if __name__=='__main__':
    main()
