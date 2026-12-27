import json
from functools import lru_cache
from pathlib import Path
@lru_cache(None)
def trees(b):
 if b==0:return {(0,)}
 out={(0,)}
 for a in trees(b-1):
  for c in trees(b-1):out.add(tuple(sorted(tuple(x+1 for x in a+c))))
 return out
@lru_cache(None)
def partitions(total,n,cap=None):
 cap=total if cap is None else min(total,cap)
 if n==0:return ((),) if total==0 else ()
 return tuple((v,)+rest for v in range(cap,0,-1) for rest in partitions(total-v,n-1,v))
bad=[];checked=0; designs=0; counts={}
for m in range(2,11):
 for h in range(1,m):
  for b in range(4):
   feasible=[(dep,freq) for dep in trees(b) if len(dep)<=m for freq in partitions(m,len(dep))]
   designs+=len(feasible); counts[str(b)]=counts.get(str(b),0)+len(feasible)
   for k in range(h,min(m,h*2**b)+1):
    best=min(sum(x*y for x,y in zip(dep,freq)) for dep,freq in feasible if sum(min(x,h) for x in freq)>=k)
    q,rem=divmod(k-h,h); freq=tuple([m-k+h]+[h]*q+([rem] if rem else []));freq=tuple(sorted(freq,reverse=True));valid=[dep for dep in trees(b) if len(dep)==len(freq)]
    if not valid:bad.append({'m':m,'h':h,'b':b,'k':k,'error':'candidate tree infeasible','frequencies':freq});continue
    formula=min(sum(x*y for x,y in zip(dep,freq)) for dep in valid);checked+=1
    if best!=formula:bad.append({'m':m,'h':h,'b':b,'k':k,'enumerated':best,'formula':formula,'frequencies':freq})
out={'m_range':[2,10],'depth_range':[0,3],'tree_frequency_designs':designs,'designs_by_depth':counts,'coverage_cases':checked,'counterexample_count':len(bad),'counterexamples':bad,'method':'Enumerated full binary-tree leaf-depth multisets and all descending positive frequency partitions of m; compared minimum weighted path cost among all assignments achieving at least k hits with the specified frequency vector under its best depth-limited tree.'}
Path(__file__).with_name('hull.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out,indent=2))

