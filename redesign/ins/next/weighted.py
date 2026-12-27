"""Exact-risk interval witnesses for heterogeneous finite families.
Only the proposal stage relies on the conic solver. Costs and bounds are
recomputed using integer ratios after repairing the action probabilities.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import prod
from pathlib import Path
import json, warnings
import numpy as np
import cvxpy as cp

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
N=10**12


def frac(x):
    return F(round(float(x)*N),N)


def masses(xs):
    w=[max(0,round(float(x)*N)) for x in xs]
    if not sum(w):
        w[0]=1
    return [F(x,sum(w)) for x in w]


def counts(caps,total):
    return [x for x in product(*(range(j+1) for j in caps)) if sum(x)==total]


def make(job):
    n=job['n']
    m=sum(n)
    G=len(n)
    B=job['B']
    h=m+1-B
    support=job['support']
    K=len(support)
    skip=counts(n,B)
    records=counts(n,h)
    mode=job['mode']
    L=job['lag']
    # options for each seed and support. The first half counts omissions;
    # the second half counts omissions inside the support.
    if mode=='zero':
        books=[[[tuple(o)+tuple(F(o[j]*k[j],n[j]) for j in range(G))]
                for k in support] for o in records]
    elif mode=='full' and L==0:
        menu=[]
        for k in support:
            choices=[]
            for t in counts(tuple(k)+tuple(x-y for x,y in zip(n,k)),h):
                choices.append(tuple(t[j]+t[j+G] for j in range(G))+tuple(t[:G]))
            menu.append(choices)
        books=[menu]
    else:
        assert max(n)==1 and mode in ('bit','full')
        def form(options):
            return [[tuple(o)+tuple(x*y for x,y in zip(o,k)) for o in options] for k in support]
        if mode=='bit':
            books=[form((a,b)) for a,b in combinations(records,2)
                   if sum(max(x,y) for x,y in zip(a,b))<=m-L]
            if not books:
                books=[form([o]) for o in records]
        else:
            books=[form([o for o in records if not any(x*y for x,y in zip(o,prefix))])
                   for prefix in counts(n,L)]
    return skip,books


def cone_square(x,y,cost):
    return cp.SOC(cost+y,cp.vstack([2*x,cost-y]),axis=0)


def propose(job,skip,books):
    n=np.array(job['n'])
    G=len(n)
    s=np.array(job['support'])
    K=len(s)
    a=np.array(list(map(lambda t:float(F(t)),job['a'])))
    r=np.array(list(map(lambda t:float(F(t)),job['r'])))
    f=s/n
    w=cp.Variable(len(skip),nonneg=True)
    lam=cp.Variable(len(books),nonneg=True)
    p=cp.sum(w)
    incl=np.array(skip).T@w
    c=[p+cp.sum(lam)==1]
    # Each row of flow selects a deterministic decoder entry conditional on type.
    flows=[]
    expr=[]
    for j,options in enumerate(books):
        vec=[]
        group=[]
        for rows in options:
            if len(rows)==1:
                vec.append(lam[j]*np.array(rows[0],dtype=float))
                group.append(None)
            else:
                z=cp.Variable(len(rows),nonneg=True)
                c.append(cp.sum(z)==lam[j])
                vec.append(np.array(rows,dtype=float).T@z)
                group.append(z)
        flows.append(group)
        expr.append(cp.vstack(vec))
    Y=sum(expr)
    H=Y[:,G:]
    W=cp.Variable(G)
    E=cp.Variable(G)
    U=cp.Variable((K,G))
    V=cp.Variable((K,G))
    absval=cp.Variable((K,G))
    c.append(cone_square(W,incl,E))
    flat=lambda x:cp.reshape(x,(K*G,),order='C')
    c.append(cone_square(flat(U),flat(H),flat(V)))
    # W and U are total probability-weighted prediction coefficients.
    linear=cp.multiply(f*r,cp.vstack([cp.multiply(a,n*p-incl)-W]*K))-cp.multiply(U,a)
    pos=(absval>=linear)
    neg=(absval>=-linear)
    obj=cp.Variable()
    bounds=(obj >= (n*p-incl)@(a*a)+cp.sum(E)+p*(s@(r*r))+
            Y[:,:G]@(a*a)+cp.sum(V+2*absval,axis=1))
    c.extend([pos,neg,bounds])
    pr=cp.Problem(cp.Minimize(obj),c)
    with warnings.catch_warnings(record=True) as notes:
        pr.solve(solver='CLARABEL',tol_gap_abs=1.e-10,tol_gap_rel=1.e-11,
                 tol_feas=1.e-11,max_iter=500)
    if pr.status not in ['optimal','optimal_inaccurate']:
        raise ArithmeticError((job,pr.status))
    probs=masses(list(w.value)+list(lam.value))
    laws=[[masses(z.value) if z is not None else [F(1)] for z in row] for row in flows]
    pi=masses(bounds.dual_value)
    ratio=lambda x,d,lim:frac(np.clip(x/max(d,1e-15),-lim,lim))
    t=[[ratio((pos.dual_value[i,j]-neg.dual_value[i,j])/2,bounds.dual_value[i],1)
        if s[i,j] else F(0) for j in range(G)] for i in range(K)]
    beta=[ratio(W.value[j],incl.value[j],r[j]) for j in range(G)]
    gamma=[[ratio(U.value[i,j],H.value[i,j],a[j]) if s[i,j] else F(0)
            for j in range(G)] for i in range(K)]
    return dict(weights=probs,laws=laws,pi=pi,t=t,beta=beta,gamma=gamma,
                status=pr.status,solver_objective=float(pr.value),
                warnings=sorted(set(str(z.message)[:120] for z in notes)))


def bounds(job,skip,books,witness):
    n=job['n']
    a=list(map(F,job['a']))
    r=list(map(F,job['r']))
    s=job['support']
    G=len(n)
    J=range(G)
    I=range(len(s))
    W=witness
    pi,t,beta,gamma=(W[k] for k in ('pi','t','beta','gamma'))
    # Exact prior bound
    u=[sum(pi[i]*F(s[i][j],n[j])*t[i][j]*r[j] for i in I) for j in J]
    moment=sum(n[j]*(a[j]**2+2*a[j]*u[j])+sum(pi[i]*s[i][j]*r[j]**2 for i in I) for j in J)
    fixed=moment-max(sum(k[j]*(a[j]+u[j])**2 for j in J) for k in skip)
    loss=lambda v,i:sum(a[j]**2*(v[j]-v[G+j]*t[i][j]**2) for j in J)
    read=min(sum(pi[i]*min(loss(v,i) for v in opts[i]) for i in I) for opts in books)
    # Exact feasible risk on every assignment
    weights=W['weights']
    p=sum(weights[:len(skip)])
    x=[sum(b[j]*w for b,w in zip(skip,weights)) for j in J]
    y=[[F(0)]*(2*G) for _ in I]
    for mass,book,laws in zip(weights[len(skip):],books,W['laws']):
        for i in I:
            for w,v in zip(laws[i],book[i]):
                if w*mass:
                    for j,b in enumerate(v):
                        y[i][j]+=mass*w*b
    hi=[]
    for i in I:
        per=F(0)
        for j in J:
            miss=n[j]*p-x[j]
            z=y[i][G+j]
            per+=miss*a[j]**2+x[j]*beta[j]**2+p*s[i][j]*r[j]**2
            per+=y[i][j]*a[j]**2+z*gamma[i][j]**2
            per+=2*abs(F(s[i][j],n[j])*r[j]*(miss*a[j]-x[j]*beta[j])-a[j]*z*gamma[i][j])
        hi.append(per)
    lo=min(fixed,read)
    upper=max(hi)
    assert 0<=lo<=upper
    return dict(lower=lo,upper=upper,gap=float(upper-lo),read_probability=float(1-p))


def solve(job):
    skip,books=make(job)
    W=propose(job,skip,books)
    return dict(job=job,proof=W,**bounds(job,skip,books,W))


def jobs():
    for which in ['special','ordinary']:
        for e in map(F,('0','1/100','1/20','1/5')):
            if not e and which=='ordinary':
                continue
            for r in map(F,('1/8','1/5','1/4')):
                a=[1+e,1-e] if which=='ordinary' else [1,1]
                v=[r*(1+e),r*(1-e)] if which=='special' else [r,r]
                for mode in ['zero','full']:
                    yield dict(case=which,e=str(e),scale=str(r),mode=mode,n=[8,8],
                               B=15,a=list(map(str,a)),r=list(map(str,v)),lag=0,
                               support=counts([8,8],12))
    for m,d,B in [(4,1,2),(4,2,3),(5,1,3),(5,2,3)]:
        a=['1','6/5','4/5','1','9/10'][:m]
        r=['7/20','11/20','3/10','2/5','1/2'][:m]
        for lag in range(B):
            for mode in ['zero','bit','full']:
                yield dict(case='small',e='-',scale='-',mode=mode,n=[1]*m,B=B,a=a,r=r,lag=lag,
                           support=counts([1]*m,d))


def main():
    import csv
    OUT.mkdir(exist_ok=True)
    rows=[]
    results=[]
    for job in jobs():
        result=solve(job)
        results.append(result)
        row={k:job[k] for k in ('case','e','scale','mode','B','lag')}
        row.update(m=sum(job['n']),d=sum(job['support'][0]),lo=float(result['lower']),
                   hi=float(result['upper']),width=result['gap'],read=result['read_probability'],
                   status=result['proof']['status'])
        rows.append(row)
        if row['width']>1e-5:
            print('Wide:',row,flush=True)
    with (OUT/'weighted.csv').open('w',newline='') as out:
        table=csv.DictWriter(out,fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    (OUT/'weighted.json').write_text(json.dumps(results,default=str,separators=(',',':'))+'\n')
    print(len(rows),max(row['width'] for row in rows),flush=True)


if __name__=='__main__':
    main()
