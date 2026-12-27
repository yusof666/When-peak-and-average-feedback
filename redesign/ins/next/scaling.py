"""Fixed residual count. Root calculations propose, rational inequalities decide."""
import csv,json
from decimal import Decimal as D,localcontext
from fractions import Fraction as F
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def rat(x):
    return F(round(x*10**52),10**52)


def candidate(m,h,r,forced=None):
    # Use the positive stationary branch as a source of witnesses only.
    B=D(m+1-h)
    e=D(m-1)
    s=D(m)
    v=D(r.numerator)/r.denominator
    def point(t):
        lam=(1-t*t).sqrt()
        P=lam*(B-1)/(e+lam) if forced is None else D(forced.numerator)/forced.denominator
        d=(B-1-P)/e
        R=d/P
        g=e+lam**2*R
        b=B/s**2
        c2=1-b*t*t
        c1=-2*b*g*t
        c0=B-1+P*(lam**2*R**2-1)-b*g*g
        rho=((c1**2-4*c2*c0).sqrt()-c1)/(2*c2)
        alpha=(g+t*rho)/s
        aa=B*alpha/s
        p=v*aa/(rho-t*d-v*(d-aa))
        den=p*d+(1-p)*aa
        z=1/den
        y=rho*z
        C=p*d*z
        A=p*P*y-t*C
        value=rho*(den-d)-t*d*(den-R)
        return value,p,P,A,C,(A+C)/(p*P),(A-C)/(p*P),z
    left,right=D('-.5'),D(0)
    assert point(left)[0]<0 and point(right)[0]>0, (m,h,r,forced)
    for j in range(208):
        t=(left+right)/2
        if point(t)[0]>0:
            right=t
        else:
            left=t
    _,p,P,A,C,xp,xm,z=point(t)
    p=rat(p)
    a=p*(rat(P) if forced is None else forced)
    return [p,a,rat(A),rat(C)],[rat(t),rat(xp),rat(xm),rat(z)]


def certify(m,h,r,bits,unlimited):
    B=m+1-h
    qmin=F(0) if bits=='full' else max(0,1-F((m-h)*2**bits,m))
    qmax=F(1) if bits=='full' else min(1,F(h*2**bits,m))
    p,a,_,_=unlimited[0]
    if a<(1-qmax)*p:
        primal,dual=candidate(m,h,r,1-qmax)
    else:
        primal,dual=unlimited
    p,a,A,C=primal
    t,xp,xm,z=dual
    assert 0<a<p<1 and 1-qmax<=a/p<=1-qmin and abs(t)<=1
    def upper(delta):
        return ((A+delta*C)**2/a+(r-A)**2/(p-a)+(m-1)**2*C*C/((B-1)*p-a)
                +m*m*(1-C)**2/(B*(1-p))-m-r*r-2*r*delta)
    hi=max(upper(1),upper(-1))
    l=(1+t)/2
    y=l*xp+(1-l)*xm
    w=(l*xp-(1-l)*xm+(m-1)*z)/m
    common=2*y*r+2*w*m-m-r*r-2*t*r
    slopes=l*xp*xp+(1-l)*xm*xm
    lo=common-max([B*w*w]+[(1-q)*slopes+q*y*y+(B-2+q)*z*z for q in [qmin,qmax]])
    assert 0<=lo<=hi and hi-lo<F(1,10**30),(m,h,r,bits,float(hi-lo))
    return dict(m=m,B=B,h=h,r=r,bits=bits,primal=primal,dual=dual,lo=lo,hi=hi)


def main():
    rows=[]
    certs=[]
    with localcontext() as ctx:
        ctx.prec=84
        for j in (6,8,10,12,16,20,24,28,32):
            m=2**j
            for h in (1,2,4):
                for r in (F(1,4),F(1,2),F(3,4)):
                    free=candidate(m,h,r)
                    group=[certify(m,h,r,b,free) for b in (0,1,2,'full')]
                    certs.extend(group)
                    p,a,A,C=free[0]
                    q=1-a/p
                    leading=(.5*float(1-r)**2/m**2)**(1/3)
                    rows.append(dict(m=m,h=h,r=str(r),read=float(p),omission=float(q),
                                     ratio_to_leading=float(q)/leading,
                                     feasible_witness_bits=((q*m/h).__ceil__()-1).bit_length(),
                                     zero_minus_full_lo=float(group[0]['lo']-group[3]['hi']),
                                     one_minus_full_lo=float(group[1]['lo']-group[3]['hi']),
                                     two_minus_full_lo=float(group[2]['lo']-group[3]['hi']),
                                     full_hi=float(group[3]['hi'])))
    out=ROOT/'results'
    (out/'scaling.json').write_text(json.dumps(certs,default=str,separators=(',',':'))+'\n')
    with (out/'scaling.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    print(len(rows),len(certs),max(float(c['hi']-c['lo']) for c in certs))


if __name__=='__main__':main()
