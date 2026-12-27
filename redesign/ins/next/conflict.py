"""Finite counterexamples. Standalone budgets achieve an identical risk target."""
from decimal import localcontext
from fractions import Fraction as F
import json
from joint import lower, sqrt_up, OUT
from scaling import candidate, certify


def instance(n):
    m=2**(3*n)
    h,r=1,F(1,2)
    b=n-1
    K=2**b
    p=m*r/(m+r)
    C=(m-1)*p/(m-p)
    a=p*(1-F(K,m))
    A=a*r/C
    mix=F(K-1,m-1)
    c=mix*p*3*n
    def risk(d):
        return ((A+d*C)**2/a+(r-A)**2/(p-a)+(m-1)**2*C*C/((m-1)*p-a)
                +m*(1-C)**2/(1-p)-m-r*r-2*r*d)
    target=risk(-1)
    assert target==risk(1) and 1-a/p==mix+(1-mix)/m
    free=candidate(m,h,r)
    full=certify(m,h,r,'full',free)
    zero=certify(m,h,r,0,free)
    R0=(m+r)**2/m-m-r*r
    pmin=p-sqrt_up(zero['hi']-R0)
    assert pmin>0 and c/pmin<1
    qmax=(1+K*c/(2*pmin))/m
    lo,dual=lower(m,h,r,qmax,free)
    assert lo<=zero['hi'] and full['lo']<=target
    item=dict(n=n,m=m,b=b,c=c,mix=mix,point=[p,a,A,C],target=target,
              zero=zero,full=full,pmin=pmin,qmax=qmax,dual=dual,lo=lo,
              separation=lo-target,relative_floor=(lo-full['hi'])/(zero['hi']-full['lo']))
    print(n,b,*[float(v) for v in (c,target,lo,lo-target,item['relative_floor'])])
    return item


def main():
    with localcontext() as ctx:
        ctx.prec=84
        rows=[instance(n) for n in (4,6,8,10,12,14)]
    OUT.mkdir(exist_ok=True)
    (OUT/'conflict.json').write_text(json.dumps(rows,default=str,separators=(',',':'))+'\n',encoding='utf8')


if __name__=='__main__':
    main()
