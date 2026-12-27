import itertools,json,time,functools,math
from pathlib import Path
from fractions import Fraction as F
A=list(map(F,['1','1.2','0.8','1']));R=list(map(F,['0.35','0.55','0.3','0.4']));m=4
results=[]; start=time.time()
def run(d,B,limit,challenge=False):
 global A,R
 A=list(map(F,['1','1','1','1'] if challenge else ['1','1.2','0.8','1']));R=list(map(F,['0.9']*4 if challenge else ['0.35','0.55','0.3','0.4']))
 Ds=([(0,1),(2,3),(0,2)] if challenge and d==2 else list(itertools.combinations(range(m),d))[:limit]);K=len(Ds); h=m+1-B; worlds=[]
 prior=[F(1,K) if challenge else F(k+1,K*(K+1)//2) for k in range(K)]
 t=lambda k,i:F(9,10) if challenge else F(1+(i+k)%4,5)
 for k,D in enumerate(Ds):
  ts=[t(k,i) for i in range(m)]
  for z in itertools.product((-1,1),repeat=m):
   for signs in itertools.product((-1,1),repeat=d):
    mass=prior[k]*F(1,2**m)
    for i,s in zip(D,signs):mass*=F(1+s*z[i]*ts[i],2)
    x=tuple(A[i]*z[i]+(R[i]*signs[D.index(i)] if i in D else 0) for i in range(m))
    worlds.append((mass,z,(D,signs),x))
 ids=tuple(range(len(worlds))); calls={'leaf':0,'query':0,'partitions':0}
 @functools.lru_cache(None)
 def leaf(ids):
  calls['leaf']+=1; w=sum((worlds[j][0] for j in ids),F());out=F()
  if not w:return out
  for i in range(m):
   s=sum((worlds[j][0]*worlds[j][3][i] for j in ids),F()); ss=sum((worlds[j][0]*worlds[j][3][i]**2 for j in ids),F());out+=ss-s*s/w
  return out
 @functools.lru_cache(None)
 def query(ids,mask,n):
  calls['query']+=1
  if n==0:
   groups={}
   for j in ids:groups.setdefault(worlds[j][2],[]).append(j)
   return sum((leaf(tuple(g)) for g in groups.values()),F())
  return min(sum((query(tuple(j for j in ids if worlds[j][1][i]==z),mask|1<<i,n-1) for z in (-1,1) if any(worlds[j][1][i]==z for j in ids)),F()) for i in range(m) if not (mask>>i)&1)
 @functools.lru_cache(None)
 def after_special(ids,mask,n,bits):
  groups={}
  for j in ids:groups.setdefault(worlds[j][2],[]).append(j)
  gs=[tuple(v) for v in groups.values()];g=len(gs)
  if bits==0:return query(ids,mask,n)
  if bits=='full':return sum((query(v,mask,n) for v in gs),F())
  best=query(ids,mask,n)
  for split in range(1,1<<(g-1)):
   one=tuple(sorted(j for i,group in enumerate(gs) if split>>i&1 for j in group)); aset=set(one); other=tuple(j for j in ids if j not in aset)
   best=min(best,query(one,mask,n)+query(other,mask,n));calls['partitions']+=1
  if n:
   for i in range(m):
    if not mask>>i&1:
     delayed=sum((after_special(tuple(j for j in ids if worlds[j][1][i]==z),mask|1<<i,n-1,bits) for z in (-1,1) if any(worlds[j][1][i]==z for j in ids)),F())
     best=min(best,delayed)
  return best
 @functools.lru_cache(None)
 def before(ids,mask,n,L,bits):
  if n==0:return leaf(ids)
  vals=[]
  if n>=1 and (mask.bit_count()>=L):vals.append(after_special(ids,mask,n-1,bits))
  for i in range(m):
   if not mask>>i&1:vals.append(sum((before(tuple(j for j in ids if worlds[j][1][i]==z),mask|1<<i,n-1,L,bits) for z in (-1,1) if any(worlds[j][1][i]==z for j in ids)),F()))
  return min(vals)
 G=sum(a*a for a in A)+sum((prior[k]*sum((R[i]**2+2*A[i]*R[i]*t(k,i) for i in D),F()) for k,D in enumerate(Ds)),F())-sum(sorted(((A[i]+sum((prior[k]*R[i]*t(k,i) for k,D in enumerate(Ds) if i in D),F()))**2 for i in range(m)),reverse=True)[:B])
 O=list(itertools.combinations(range(m),h)); checks=[]
 for L in (range(B) if challenge else (0,B-1)):
  for bits in (0,1,'full'):
   maxmsg=1 if bits==0 else 2 if bits==1 else len(O); candidates=[]
   for num in range(1,min(maxmsg,len(O))+1):
    for book in itertools.combinations(O,num):
     if len(set().union(*map(set,book)))>m-L:continue
     H=sum((prior[k]*min(sum((A[i]**2*(1-(t(k,i)**2 if i in D else 0)) for i in omit),F()) for omit in book) for k,D in enumerate(Ds)),F());candidates.append(H)
   target=min(G,min(candidates));actual=before(ids,0,B,L,bits)
   checks.append({'L':L,'messages':str(bits),'actual':str(actual),'candidate':str(target),'difference':str(actual-target)})
 print('finished',d,B,'checks',checks,'calls',calls,flush=True)
 return {'challenge':challenge,'m':m,'d':d,'B':B,'supports':[list(D) for D in Ds],'worlds':len(worlds),'checks':checks,'calls':calls}
for d,B,limit in [(1,2,4),(2,3,3)]:results.append(run(d,B,limit))
for d,B,limit in [(1,3,4),(2,3,3)]:results.append(run(d,B,limit,True))
bad=[{'case':(r['d'],r['B']),'check':v} for r in results for v in r['checks'] if v['difference']!='0']
out={'results':results,'counterexample_count':len(bad),'counterexamples':bad,'elapsed_seconds':round(time.time()-start,3),'note':'All probabilities, values and comparisons exact Fraction. Binary message can occur immediately after the special query or after additional ordinary queries. Full message reveals special record.'}
Path(__file__).with_name('small_check.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out,indent=2))
