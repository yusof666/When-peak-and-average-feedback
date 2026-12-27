"""Design-unbiased finite communication extension with rational certificates."""
from fractions import Fraction as F
from itertools import combinations
import json,csv,sys,warnings
from pathlib import Path
import numpy as np
import cvxpy as cp
from weighted import ROOT,OUT,frac,masses
sys.path.insert(0,str(ROOT.parent))
from frontier import single_actions


def acts(m,B,mode):
    # Tuple = p, a, expected bits. Every convex combination gives valid sampling.
    h=m+1-B
    if mode.startswith('mean'):
        cap=F(mode[4:])
        pts={(1,1-a.overlap,a.cost) for a in single_actions(m,h)[1:]}
        pts.update((1,a.overlap,a.cost) for a in single_actions(m,m-h)[1:])
    else:
        M={'zero':1,'one':2,'full':m}[mode]
        pts={(1,max(0,1-F(M*h,m)),0),(1,min(1,F(M*(m-h),m)),0)}
        cap=F(0)
    return [tuple(map(F,x)) for x in [(0,0,0)]+sorted(pts)],cap


def vertices(pts,cap):
    for a in pts:
        if a[2]<=cap:
            yield a[:2]
        if a[2]<cap:
            for b in pts:
                if b[2]>cap:
                    u=(cap-a[2])/(b[2]-a[2])
                    yield tuple((1-u)*x+u*y for x,y in zip(a,b))[:2]


def lower(m,B,r,pts,cap,t,x1,x2,z):
    # For any u,v>=0 in a perspective, u^2/v >= 2xu-x^2v.
    l=(1+t)/2
    y=l*x1+(1-l)*x2
    w=(l*x1-(1-l)*x2+(m-1)*z)/m
    def floor(p,a):
        return (2*r*y+2*m*w-m-r*r-2*t*r
                -a*(l*x1*x1+(1-l)*x2*x2)-(p-a)*y*y
                -((B-1)*p-a)*z*z-B*(1-p)*w*w)
    return min(floor(p,a) for p,a in vertices(pts,cap))


def upper(m,B,r,p,a,A,C):
    def term(x,d):
        if d==0:
            assert x==0
            return F(0)
        assert d>0
        return x*x/d
    return max(term(A+s*C,a)+term(r-A,p-a)+term((m-1)*C,(B-1)*p-a)
               +term(m*(1-C),B*(1-p))-m-r*r-2*s*r for s in (-1,1))


def improve(m,B,r,pts,cap):
    # Recover a supporting quadratic directly. Primal slopes become ill
    # conditioned when the joint inspection event is very rare.
    l,X,Y,Z,tau,q1,q2=cp.Variable(7)
    t=2*l-1
    y=X+Y
    w=(X-Y+(m-1)*Z)/m
    cons=[l>=1e-9,l<=1-1e-9,q1>=cp.quad_over_lin(X,l),q2>=cp.quad_over_lin(Y,1-l)]
    for p,a in sorted(set(vertices(pts,cap))):
        cons.append(tau<=2*float(r)*y+2*m*w-m-float(r*r)-2*t*float(r)
                    -float(a)*(q1+q2)-float(p-a)*cp.square(y)
                    -float((B-1)*p-a)*cp.square(Z)-float(B*(1-p))*cp.square(w))
    prog=cp.Problem(cp.Maximize(tau),cons)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        prog.solve(solver='CLARABEL',tol_gap_abs=1e-11,tol_gap_rel=1e-11,
                   tol_feas=1e-11,max_iter=400)
    return [frac(t.value),frac(X.value/l.value),frac(Y.value/(1-l.value)),frac(Z.value)]


def one(m,B,r,mode):
    pts,cap=acts(m,B,mode)
    k=F(B-1,m)
    if r>=1/k:
        p,a,A,C=F(1),k,k*r,F(1)
        # No message is needed. Give explicit probabilities of the endpoint mix.
        if mode.startswith('mean'):
            ws=[F(int(pt==(1,k,0))) for pt in pts]
        else:
            lo,hi=pts[1][1],pts[-1][1]
            ws=[F(0),F(1)] if lo==hi else [F(0),(hi-k)/(hi-lo),(k-lo)/(hi-lo)]
        dual=[F(0),r+1/k,r-1/k,1/k]
        status='analytic'
    else:
        prob=cp.Variable(len(pts),nonneg=True)
        pv,av,bits=np.array(pts,dtype=float).T@prob
        x=cp.Variable()
        y=cp.Variable()
        loss=cp.Variable()
        common=(cp.quad_over_lin(float(r)-x,pv-av)
                +cp.quad_over_lin((m-1)*y,(B-1)*pv-av)
                +cp.quad_over_lin(m*(1-y),B*(1-pv))-m-float(r*r))
        cuts=[loss>=cp.quad_over_lin(x+d*y,av)+common-2*d*float(r) for d in (1,-1)]
        prog=cp.Problem(cp.Minimize(loss),[cp.sum(prob)==1,bits<=float(cap)]+cuts)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            prog.solve(solver='CLARABEL',tol_gap_abs=1e-11,tol_gap_rel=1e-11,
                       tol_feas=1e-11,max_iter=400)
        status=prog.status
        if status not in ('optimal','optimal_inaccurate'):
            raise ArithmeticError((m,B,r,status))
        ws=masses(prob.value)
        spent=sum(v*pt[2] for v,pt in zip(ws,pts))
        if spent>cap:
            ws=[v*cap/spent for v in ws]
            ws[0]+=1-sum(ws)
        p,a=[sum(v*pt[j] for v,pt in zip(ws,pts)) for j in (0,1)]
        A,C=frac(x.value),frac(y.value)
        if not a: A=C=F(0)
        if p==a: A=r
        if p==1: C=F(1)
        if (B-1)*p==a: C=F(0)
        assert 0<a<p and (B-1)*p>a
        dual=[max(F(-1),min(F(1),frac(np.asarray(cuts[0].dual_value-cuts[1].dual_value).item()))),
              frac((A+C)/a),frac((A-C)/a),frac((m-1)*C/((B-1)*p-a))]
    assert sum(ws)==1 and min(ws)>=0 and sum(v*pt[2] for v,pt in zip(ws,pts))<=cap
    assert all(sum(v*pt[j] for v,pt in zip(ws,pts))==target for j,target in enumerate([p,a]))
    lo=lower(m,B,r,pts,cap,*dual)
    hi=upper(m,B,r,p,a,A,C)
    if hi-lo>F(1,10**8):
        new=improve(m,B,r,pts,cap)
        val=lower(m,B,r,pts,cap,*new)
        if val>lo:
            dual,lo=new,val
    if hi-lo>F(1,10**8):
        # If the information limit is slack, equalize the coefficients of
        # p and a in the affine minorant. Accept only a better exact bound.
        from scipy.optimize import root
        t,x1,x2,z=map(float,dual)
        l=(1+t)/2
        def equations(v):
            a1,a2=v
            y=l*a1+(1-l)*a2
            w=(l*a1-(1-l)*a2+(m-1)*z)/m
            return [y*y+z*z-l*a1*a1-(1-l)*a2*a2,B*w*w-y*y-(B-1)*z*z]
        sol=root(equations,[x1,x2])
        if sol.success:
            new=[frac(t),frac(sol.x[0]),frac(sol.x[1]),frac(z)]
            val=lower(m,B,r,pts,cap,*new)
            if val>lo:
                dual,lo=new,val
    assert 0<=lo<=hi
    return dict(m=m,B=B,r=r,mode=mode,lower=lo,upper=hi,width=float(hi-lo),
                status=status,primal=[p,a,A,C],dual=dual,weights=ws,actions=pts,cap=cap)


def main():
    rows=[]
    for m in (3,5,8,16):
        for B in sorted({2,m-1,m}):
            for r in sorted({F(1,2),F(1),F(m,B-1),F(6*m,5*(B-1))}):
                for mode in ('zero','one','mean1/8','mean1/2','full'):
                    rows.append(one(m,B,r,mode))
    (OUT/'unbiased.json').write_text(json.dumps(rows,default=str,indent=1)+'\n')
    with (OUT/'unbiased.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('m B r mode lo hi width p a status'.split())
        for row in rows:
            w.writerow([row[k] for k in ('m','B','r','mode')]+
                       [float(row[k]) for k in ('lower','upper','width')]+
                       [float(x) for x in row['primal'][:2]]+[row['status']])
    print(len(rows),max(x['width'] for x in rows),sum(x['width']>1e-5 for x in rows))


if __name__=='__main__':
    main()
