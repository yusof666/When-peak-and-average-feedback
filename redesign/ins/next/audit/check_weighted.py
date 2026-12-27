import json,itertools
from fractions import Fraction as F
from pathlib import Path
P=Path(__file__).resolve().parent
rows=json.loads((P.parent/'results/weighted.json').read_text(encoding='utf8'))
def alloc(caps,total):
 return [v for v in itertools.product(*(range(x+1) for x in caps)) if sum(v)==total]
def actions(job):
 n=job['n']; G=len(n); m=sum(n); B=job['B']; h=m+1-B; supp=job['support']; lag=job['lag']; mode=job['mode']
 skip=alloc(n,B); rec=alloc(n,h)
 if mode=='zero': books=[[[tuple(o)+tuple(F(o[j]*k[j],n[j]) for j in range(G))] for k in supp] for o in rec]
 elif mode=='full' and lag==0:
  books=[[[(tuple(v[j]+v[j+G] for j in range(G))+tuple(v[:G])) for v in alloc(tuple(k)+tuple(n[j]-k[j] for j in range(G)),h)] for k in supp]]
 else:
  assert max(n)==1
  def form(opts):return [[tuple(o)+tuple(x*y for x,y in zip(o,k)) for o in opts] for k in supp]
  if mode=='bit':
   books=[form((a,b)) for a,b in itertools.combinations(rec,2) if sum(max(x,y) for x,y in zip(a,b))<=m-lag]
   if not books: books=[form([o]) for o in rec]
  else: books=[form([o for o in rec if not any(x*y for x,y in zip(o,p))]) for p in alloc(n,lag)]
 return skip,books

def verify(i,row):
 j=row['job']; p=row['proof']; n=j['n']; G=len(n); B=j['B']; h=sum(n)+1-B; K=j['support']; a=list(map(F,j['a'])); r=list(map(F,j['r'])); beta=list(map(F,p['beta'])); gamma=[list(map(F,x)) for x in p['gamma']]; pi=list(map(F,p['pi'])); t=[list(map(F,x)) for x in p['t']]; w=list(map(F,p['weights'])); skip,books=actions(j); laws=[[[F(z) for z in law] for law in book] for book in p['laws']]; errs=[]
 def require(cond,msg):
  if not cond: errs.append(msg)
 require(len(pi)==len(K) and sum(pi)==1 and all(x>=0 for x in pi),'invalid pi')
 require(len(t)==len(K) and all(len(x)==G and all(-1<=v<=1 for v in x) for x in t),'invalid t')
 require(len(w)==len(skip)+len(books) and sum(w)==1 and all(x>=0 for x in w),'invalid weights')
 require(len(laws)==len(books),'book count mismatch')
 for book,law in zip(books,laws):
  require(len(law)==len(K),'law support count')
  for opts,probs,k in zip(book,law,K):
   require(len(opts)==len(probs) and sum(probs)==1 and all(x>=0 for x in probs),'invalid law')
   for opt in opts:
    o=opt[:G]; v=opt[G:]
    require(sum(o)==h and all(0<=o[g]<=n[g] and 0<=v[g]<=k[g] and 0<=o[g]-v[g]<=n[g]-k[g] for g in range(G)),'invalid omission')
  if j['mode']=='bit': require(all(len(opts)<=2 for opts in book),'bit budget')
  if j['lag'] and max(n)==1:
   prefix=set(range(sum(n)))
   for opts in book:
    for opt in opts: prefix &= {g for g in range(G) if opt[g]==0}
   require(len(prefix)>=j['lag'],'delay')
 for x in skip: require(sum(x)==B and all(0<=x[g]<=n[g] for g in range(G)),'skip count')
 upper=F(row['upper']); worst=F(-1); cases=0
 for ki,k in enumerate(K):
  for delta in itertools.product((-1,1),repeat=G):
   total=F(0)
   for weight,x in zip(w,skip):
    cost=F(0)
    for g in range(G):
     f=F(k[g],n[g]); u=F(x[g],n[g]); z=delta[g]
     cost+=n[g]*(u*(beta[g]**2+f*r[g]**2-2*f*beta[g]*r[g]*z)+(1-u)*(a[g]**2+f*r[g]**2+2*f*a[g]*r[g]*z))
    total+=weight*cost
   for bi,(book,law) in enumerate(zip(books,laws)):
    for opt,prob in zip(book[ki],law[ki]):
     cost=sum(opt[g]*a[g]**2+opt[G+g]*(gamma[ki][g]**2-2*a[g]*gamma[ki][g]*delta[g]) for g in range(G))
     total+=w[len(skip)+bi]*prob*cost
   worst=max(worst,total); cases+=1
   if total>upper: errs.append('risk exceeds upper k=%d delta=%s'%(ki,delta))
 # Bayesian actions are chosen before seeing k for skip; read decoder chooses per support.
 skips=[]
 for x in skip:
  cost=F(0)
  for ki,k in enumerate(K):
   for g in range(G):
    f=F(k[g],n[g]); u=F(x[g],n[g]); z=t[ki][g]
    cost+=pi[ki]*n[g]*(a[g]**2+2*a[g]*r[g]*f*z+r[g]**2*f-u*(a[g]+r[g]*sum(pi[v]*F(K[v][g],n[g])*t[v][g] for v in range(len(K))))**2)
  skips.append(cost)
 reads=[]
 for book in books:
  cost=F(0)
  for ki,k in enumerate(K):
   costs=[]
   for opt in book[ki]:
    costs.append(sum(a[g]**2*(opt[g]-opt[G+g]*t[ki][g]**2) for g in range(G)))
   cost+=pi[ki]*min(costs)
  reads.append(cost)
 bayes=min(skips+reads); lower=F(row['lower'])
 require(bayes==lower,'lower mismatch')
 require(worst==upper,'upper mismatch')
 require(lower<=upper,'reversed certificate')
 return {'row':i,'case':j['case'],'mode':j['mode'],'lag':j['lag'],'support_sign_cases':cases,'skip_actions':len(skip),'books':len(books),'computed_lower':str(bayes),'reported_lower':str(lower),'computed_upper':str(worst),'reported_upper':str(upper),'errors':errs}
results=[verify(i,x) for i,x in enumerate(rows)]
out={'method':'Exact Fraction calculations from actions and posterior means; independently enumerate every support and all group agreement signs. Input actions reconstructed from make(job) ordering; no call to main implementation or bound functions. Zero-bit grouped omissions use their exact randomized expected overlap. Local random action and law probabilities checked exactly.','source':'redesign/ins/next/results/weighted.json','command':'python redesign/ins/next/audit/check_weighted.py','rows_checked':len(results),'support_sign_cases':sum(x['support_sign_cases'] for x in results),'failure_rows':sum(bool(x['errors']) for x in results),'rows':results}
(P/'weighted_check.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
print(json.dumps({'rows':len(results),'support_sign_cases':out['support_sign_cases'],'failure_rows':out['failure_rows'],'sample_errors':[(x['row'],x['errors'][:2]) for x in results if x['errors']][:5]}))
