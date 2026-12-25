"""A separate, rigorous computation using positive moments. Standard library only.
Run python -I -B moments.py. Integer endpoints are rounded outwards at every update.
"""
from math import comb
from fractions import Fraction as Q
import json

def floor_q(x):return x.numerator//x.denominator
def ceil_q(x):return -floor_q(-x)
def enclose(N=84,places=56,steps=108):
    # V=3-4X in [0,1]. For d children write W=(V1+...+Vd)/d.
    # V'=(6-3d+dW)/(2+3d-dW). All Taylor coefficients at zero are nonnegative.
    B=10**places
    triples=[[comb(i,j) for j in range(i+1)] for i in range(N+1)]
    def coeffs(d):
        # Compute the powers by multiplying by the numerator, then recursively
        # dividing by the affine denominator. No floating point.
        a=2+3*d
        power=[Q(1)]+[Q(0)]*N
        out=[]
        for k in range(1,N+1):
            line=[]
            for j,v in enumerate(power):
                y=(6-3*d)*v
                if j:y+=d*(power[j-1]+line[-1])
                line.append(y/a)
            power=line
            assert all(x>=0 for x in power)
            tail=Q(6-2*d,2+2*d)**k-sum(power)
            assert tail>=0
            out.append(([floor_q(B*x) for x in power],[ceil_q(B*x) for x in power],ceil_q(B*tail)))
        return out
    C={d:coeffs(d) for d in (1,2)}
    def merge(q,t,d,upper):
        # q contains moments of the average of d-1 independent variables,
        # t those of one more variable. Scale is B for every entry.
        h=[]
        for j,col in enumerate(triples):
            v=sum(c*q[i]*t[j-i]*(d-1)**i for i,c in enumerate(col))
            denom=B*(d**j)
            h.append(min(B,(v+(denom-1 if upper else 0))//denom))
        return h
    def dot(coef,vals):
        return sum(a*b for a,b in zip(coef,vals))
    def update(x,upper):
        t=merge(x,x,2,upper)
        ans=[B]
        for row,col in zip(C[1],C[2]):
            s=dot(row[upper],x)+dot(col[upper],t)
            if upper:s+=B*(row[2]+col[2])+2*B-1
            ans.append(min(B,s//(2*B)))
        # Exact moments satisfy both the old and the new enclosure.
        return [(min if upper else max)(a,b) for a,b in zip(x,ans)]
    def A(x,d,upper):
        h=x
        for i in range(2,d+1):h=merge(h,x,i,upper)
        # Each escape is (3-V)/4. Symmetrize the numerator before expanding.
        r=Q(d,3*d-2)
        y=sum(Q(v,B)*r**j for j,v in enumerate(h))
        if upper:y+=r**(N+1)/(1-r)
        return (1+2*y/(3*d-2))/d
    lo=[B]+[0]*N;hi=[B]*(N+1)
    record=[]
    for it in range(steps+1):
        if it in {0,2,6,12,24,48,72,steps}:
            y=Q(1,2)+Q(3,2)*A(lo,3,0)/A(hi,2,1)
            z=Q(1,2)+Q(3,2)*A(hi,3,1)/A(lo,2,0)
            assert y<=z
            q=10**26
            record.append([it,floor_q(q*y),ceil_q(q*z)])
        if it<steps:
            lo,hi=update(lo,0),update(hi,1)
            assert all(0<=a<=b<=B for a,b in zip(lo,hi))
    return dict(moment_order=N,digits=places,scale=q,columns=['iteration','lower','upper'],bounds=record)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    check=enclose(N=21,places=22,steps=32)
    full=enclose()
    _,a,b=full['bounds'][-1]
    _,c,d=check['bounds'][-1]
    assert c<=a<=b<=d
    assert 1317022880*10**17<=a<=b<=1317543617*10**17
    print(json.dumps(dict(low_order=check,high_order=full),indent=2))
