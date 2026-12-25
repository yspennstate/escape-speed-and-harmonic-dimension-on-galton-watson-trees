"""Rigorous rational bounds on the right speed slope for offspring 0 or 2.
Use python -I -B slope.py. The default precision choices affect tightness only.
"""
import json
from fractions import Fraction

B=1<<40
T=1<<76

def convolution(a,n):
    # Coefficients are nonnegative with total at most 2^120. Each fits in
    # one 128-bit digit, leaving no cross-digit carries. Shift the support.
    assert sum(a)==B and 1<=n<=3
    m=len(a)
    l=next(i for i,x in enumerate(a) if x)
    k=next(i for i,x in enumerate(reversed(a)) if x)
    poly=int.from_bytes(b''.join(x.to_bytes(16,'little') for x in a[l:m-k]),'little')
    length=(m-k-l-1)*n+1
    raw=memoryview((poly**n).to_bytes(16*length,'little'))
    c=[0]*(n*l)+[int.from_bytes(raw[i:i+16],'little') for i in range(0,len(raw),16)]+[0]*(n*k)
    assert len(c)==n*(m-1)+1 and sum(c)==B**n
    return c

def update(a,m,lower):
    # Exact distribution for one or two children, each with probability 1/2.
    s=convolution(a,2)
    for j,x in enumerate(a):s[j]+=B*x
    assert sum(s)==2*B*B
    y=[0]*(m+1)
    for j,x in enumerate(s):
        if not x:continue
        den=j+m//2
        bin=(m*j+(0 if lower else den-1))//den
        y[bin]+=x
    # The lower stochastic bound needs the larger cumulative probabilities.
    acc=prev=0
    for j,x in enumerate(y):
        acc+=x
        now=(acc+(2*B-1 if lower else 0))//(2*B)
        y[j]=now-prev
        prev=now
    assert min(y)>=0 and sum(y)==B and not any(y[:m//2]) and not any(y[3*m//4+1:])
    return y

def mean_bound(a,m,n,lower):
    # E[S/(n*(S-1/2))] for a sum of n independent grid variables.
    total=0
    for j,c in enumerate(convolution(a,n)):
        if not c:continue
        den=n*(j-m//2)
        assert den>0
        total+=(T*c*j+(0 if lower else den-1))//den
    return Fraction(total,T*B**n)

def slope_pair(low,high,m):
    # The function of S decreases. The smaller mean uses the upper law.
    a_low,a_high=mean_bound(high,m,2,True),mean_bound(low,m,2,False)
    b_low,b_high=mean_bound(high,m,3,True),mean_bound(low,m,3,False)
    left=Fraction(1,2)+Fraction(3,2)*b_low/a_high
    right=Fraction(1,2)+Fraction(3,2)*b_high/a_low
    assert left<=right and a_low<=a_high and b_low<=b_high
    return left,right

def check():
    u=[0,B//4,0,3*B//4,0]
    for n in [1,2,3]:
        v=[1]
        for _ in range(n):
            c=[0]*(len(v)+len(u)-1)
            for j,x in enumerate(v):
                for i,y in enumerate(u):c[i+j]+=x*y
            v=c
        assert convolution(u,n)==v

def bounds(m,depths):
    assert m%4==0
    low=[0]*(m+1);low[m//2]=B
    high=[0]*(m+1);high[3*m//4]=B
    rows=[]
    for i in range(max(depths)+1):
        if i in depths:
            a,b=slope_pair(low,high,m)
            if i==0:assert a<=Fraction(8,7) and b>=Fraction(3,2)
            q=10**9
            lo=a.numerator*q//a.denominator
            hi=-((-b.numerator*q)//b.denominator)
            rows.append([i,lo,hi,hi-lo])
        if i<max(depths):
            low=update(low,m,True)
            high=update(high,m,False)
    return rows

if __name__=='__main__':
    if not __debug__:raise RuntimeError('keep assertions enabled')
    check()
    ans={}
    for m,ns in [(128,[0,1,2,4,8,16,24]),(4096,[0,1,2,3,4,6,8,10,12,16,20,24])]:
        ans[str(m)]=bounds(m,ns)
    print(json.dumps(dict(law={'0':'1/4','2':'3/4'},bias='1/2',scale=10**9,
                     columns=['depth','lower','upper','width'],grids=ans),indent=2))
