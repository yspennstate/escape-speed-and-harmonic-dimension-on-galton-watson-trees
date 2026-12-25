"""Check the surviving-tree identity by rational arithmetic on finite laws.
For a general bias the A_r are formal positive test inputs subject to the
single recursion for A_0. At one they are the exact simple-walk averages.
No external packages. Use python -I -B check_leaves.py.
"""
from fractions import Fraction as Q
from math import comb
import json

def cases():
    # For an assigned extinction probability, mix a line with a 0,d law.
    for d in range(2,9):
        for q in [Q(1,8),Q(2,5),Q(1,2),Q(3,4),Q(17,19)]:
            for u in [Q(0),Q(1,4),Q(7,9)]:
                w=(1-u)*(1-q)/(1-q**d)
                a={0:1-u-w,1:u,d:w}
                assert sum(a[j]*q**j for j in a)==q
                assert sum(j*a[j] for j in a)>1
                yield a,q

def one_case(a,q):
    p=1-q
    m=sum(j*a[j] for j in a)
    mu=sum(j*a[j]*q**(j-1) for j in a if j>0)
    assert 0<mu<1<m
    d=max(a)
    def mass(j,r):
        return a[j]*comb(j,r)*p**r*q**(j-r)
    pi={r:sum(mass(j,r) for j in a if j>=r)/p for r in range(1,d+1)}
    assert pi[1]==mu and sum(pi.values())==1 and sum(r*pi[r] for r in pi)==m
    for lam in [mu+(1-mu)/32,mu+(1-mu)/2,Q(1),1+(m-1)/2]:
        A={r:Q(1,r+1) if lam==1 else Q((2*r+1),(r+2)**2) for r in pi}
        B=sum(r*pi[r]*A[r-1] for r in pi if r>1)
        A[0]=B/(lam-mu)
        assert A[0]>0
        def direct(sign):
            return sum((j+sign*lam)*A[r]*mass(j,r) for j in a for r in range(j+1))
        def reduced(sign):
            return sum((r+sign*lam)*pi[r]*A[r] for r in pi)
        assert direct(-1)==p*reduced(-1)
        assert direct(1)==p*reduced(1)+2*q*lam*A[0]
        assert direct(-1)/direct(1)==p*(lam-mu)*reduced(-1)/(p*(lam-mu)*reduced(1)+2*q*lam*B)
        if lam==1:
            assert A[0]==1
            assert direct(-1)/direct(1)==sum(a[j]*Q(j-1,j+1)*(1-q**(j+1)) for j in a)/(1-q*q)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    n=0
    for prob,extinction in cases():
        one_case(prob,extinction)
        n+=1
    print(json.dumps(dict(laws=n,formal_tests=3*n,simple_walk_checks=n),indent=2))
