"""Joint hard / expected bits. Fractions certify; Decimal proposes dual slopes."""
from decimal import localcontext
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import csv
import json
from scaling import candidate, certify

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'joint'


def phi(u):
    j=int(u)
    return 1-F(1,2**j)+(u-j)/2**(j+1)


def sqrt_up(z):
    n=10**45
    assert z>=0
    return F(isqrt(z.numerator*n*n//z.denominator)+1,n)


def lower(m,h,r,qmax,free):
    """Enlarge the feasible set to 0 <= q <= qmax."""
    B=m+1-h
    p,a,_,_=free[0]
    if p-a>p*qmax:
        _,dual=candidate(m,h,r,1-qmax)
    else:
        dual=free[1]
    t,x1,x2,z=dual
    assert abs(t)<=1
    w=(1+t)/2
    y=w*x1+(1-w)*x2
    d=(w*x1-(1-w)*x2+(m-1)*z)/m
    cost=[B*d*d]
    for q in (F(0),qmax):
        cost.append((1-q)*(w*x1*x1+(1-w)*x2*x2)+q*y*y+(B-2+q)*z*z)
    return 2*(y*r+d*m)-m-r*r-2*t*r-max(cost),dual


def upper(m,h,r,b,c):
    """Put all nondefault leaves at depth b and mix neighboring trees."""
    B=m+1-h
    K=2**b
    p=B*r/(m+r)
    C=(B-1)*p/(B-p)
    q0=F(1,2*2**(2*((m.bit_length()-1)//3)))
    assert h*K<=m and q0>=F(h,m)
    # Each tuple has conditional mean length, hit probability, shortest leaf.
    curves=[]
    for j in range(b+1):
        other=F(h*(K-2**(b-j)),m)
        curves.append((j+(b-j)*other,F(h,m)+other,j))
    best=curves[0]
    for v,w in zip(curves,curves[1:]):
        if p*v[0]>c or v[1]>q0:break
        t=min(F(1),(c/p-v[0])/(w[0]-v[0]),(q0-v[1])/(w[1]-v[1]))
        best=(v[0]+t*(w[0]-v[0]),v[1]+t*(w[1]-v[1]),v[2],t)
    ell,q,j,t=best
    a=p*(1-q)
    A=a*r/C
    def risk(s):
        return ((A+s*C)**2/a+(r-A)**2/(p-a)+(m-1)**2*C*C/((B-1)*p-a)
                +m*m*(1-C)**2/(B*(1-p))-m-r*r-2*r*s)
    assert risk(-1)==risk(1) and 0<q<1 and p*ell<=c
    return risk(1),[p,a,A,C],j,t,p*ell


def calculate(n,m,h,r,b,c,free,full):
    B=m+1-h
    R0=(m+r)**2/B-m-r*r
    hi,point,j,t,spent=upper(m,h,r,b,c)
    pmin=B*r/(m+r)-sqrt_up(hi-R0)
    assert 0<pmin<=point[0]
    qmax=min(1,F(h,m)*(1+2**b*phi(min(F(b),c/pmin))))
    lo,dual=lower(m,h,r,qmax,free)
    assert lo<=hi and hi>=full['lo'] and 1-point[1]/point[0]<=qmax
    x=min(F(1,2),F(h*2**b,2**n)*phi(c/r))
    limit=r*(x*x+(1-r)**2/x)-F(3,8)
    gap_lo=max(F(0),lo-full['hi'])
    gap_hi=hi-full['lo']
    item=dict(n=n,m=m,h=h,r=r,b=b,c=c,point=point,j=j,t=t,spent=spent,
              pmin=pmin,qmax=qmax,dual=dual,lo=lo,hi=hi,full=full,
              x=x,limit=limit,gap_lo=gap_lo,gap_hi=gap_hi)
    compact=dict(n=n,m=m,b=b,c=str(c),spent=float(spent),shortest_j=j,
                 upper_mix=float(t),gap_lo=float(gap_lo),gap_hi=float(gap_hi),
                 scaled_lo=float(gap_lo*2**(4*n)),scaled_hi=float(gap_hi*2**(4*n)),
                 limit_gap=float(limit))
    return item,compact


def main():
    rows=[]
    certs=[]
    h,r=1,F(1,2)
    with localcontext() as ctx:
        ctx.prec=84
        for n in (4,6,8,10,12,14):
            m=2**(3*n)
            free=candidate(m,h,r)
            full=certify(m,h,r,'full',free)
            for b in (n-1,n,n+1):
                for c in (F(1,4),F(1,2),F(1),F(2)):
                    rec,row=calculate(n,m,h,r,b,c,free,full)
                    certs.append(rec)
                    rows.append(row)
    OUT.mkdir(exist_ok=True)
    (OUT/'certificates.json').write_text(json.dumps(certs,default=str,separators=(',',':'))+'\n',encoding='utf8')
    with (OUT/'frontier.csv').open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    print(len(rows),'certificates',sum(z['gap_lo']>0 for z in certs),'strict')


if __name__=='__main__':
    main()
