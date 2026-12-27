"""Post-grid analytic extension: exact rate versus commitment latency."""
import csv,sys
from fractions import Fraction as F
from pathlib import Path
from math import comb
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from frontier import Task,at_overlap,one_bit


def delayed(m,d,h,L):
    v=m-L
    a=min(h,v-h)
    base=F(d*h,m)
    q1=one_bit(m,d,a)-F(d*a,m)+base
    qfull=F(sum(min(k,h)*comb(v,k)*comb(L,d-k)
                for k in range(min(v,d)+1)),comb(m,d))
    assert base<=q1<=qfull<=min(d,h)
    assert (qfull==min(d,h))==(L<=max(0,d-h))
    return base,q1,qfull


def pair_count(m,d,L):
    v=m-L
    s=v-(m-d)-1
    if s<=0:
        return None
    a,b=divmod(v,s)
    return (s-b)*comb(a,2)+b*comb(a+1,2)


def main():
    rows=[]
    for m,d,h,r in [(16,12,2,F(1,8)),(16,12,2,F(1,5)),(16,12,2,F(1,4)),
                     (8,3,2,F(1,3)),(32,8,8,F(1,4))]:
        task=Task(m,d,m+1-h,r)
        full=at_overlap(task,min(h,d))
        for L in range(m-h+1):
            base,q1,qfull=delayed(m,d,h,L)
            R0,R1,RL=[at_overlap(task,v) for v in (base,q1,qfull)]
            strict=R0.lower>full.upper
            equal=not strict and full.lower<=R0.upper and R0.lower<=full.upper
            assert strict or equal
            if not strict:
                w=d*r*r
                assert not (0<w<1 and h>=2 and w+F((h-1)**2,task.B)+
                         F(min(h,d)*(h-1)**2*m*m,task.B**2*d)/w>1)
                M=1
            elif h==2:
                M=pair_count(m,d,L)
            else:
                assert h==d
                M=comb(m,d) if L==0 else None
            if M is None:
                assert RL.lower>full.upper
            else:
                assert RL.lower<=full.upper and full.lower<=RL.upper
            rows.append(dict(m=m,d=d,h=h,B=task.B,r=str(r),lag=L,base=str(base),
                       q_one=str(q1),q_full_delayed=str(qfull),zero=float(R0.upper),
                       one=float(R1.upper),delayed=float(RL.upper),immediate=float(full.upper),
                       min_words=M if M else 'unattainable',
                       min_bits=(M-1).bit_length() if M else 'unattainable',
                       lower=str(RL.lower),upper=str(RL.upper)))
    with (ROOT/'results'/'delay.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(len(rows),'exact latency configurations')


if __name__=='__main__': main()
