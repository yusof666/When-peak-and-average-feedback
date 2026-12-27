import json,math,heapq,itertools
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
P=Path(__file__).resolve().parent.parent/'results'/'unbiased.json'; rows=json.loads(P.read_text(encoding='utf-8-sig'));bad=[];groups={};maxwidth=F(); maxerr=F(); countvertices=0; maxover=F(); affected=[]

def huff(m,g,c):
 if c<=g:return F()
 sizes=[g]*(c//g)+([c%g] if c%g else []);sizes[0]+=m-c;heapq.heapify(sizes);cost=0
 while len(sizes)>1:
  s=heapq.heappop(sizes)+heapq.heappop(sizes);cost+=s;heapq.heappush(sizes,s)
 return F(cost,m)
def actions(m,B,mode):
 h=m+1-B;k=F(B-1,m);out=[(F(),F(),F())]
 if mode=='zero':return out+[(F(1),k,F())]
 if mode=='one':return out+[(F(1),max(F(),1-F(2*h,m)),F()),(F(1),min(F(1),F(2*(B-1),m)),F())]
 if mode=='full':return out+[(F(1),F(),F()),(F(1),F(1),F())]
 out += [(F(1),F(c,m),huff(m,B-1,c)) for c in range(B-1,m+1)]
 out += [(F(1),1-F(c,m),huff(m,h,c)) for c in range(h,m+1)]
 return out
def vertices(pts,cap):
 pts=list(set(pts));out={(p,a) for p,a,c in pts if c<=cap}
 for (p,a,c),(q,b,d) in itertools.combinations(pts,2):
  if c!=d and min(c,d)<cap<max(c,d):
   t=(cap-c)/(d-c);out.add((p+t*(q-p),a+t*(b-a)))
 return out
def div(n,d):
 if d==0:return F() if n==0 else None
 if d<0:return None
 return n/d
def risk(m,B,r,p,a,A,C,delta):
 terms=[div((A+delta*C)**2,a),div((r-A)**2,p-a),div((m-1)**2*C*C,(B-1)*p-a),div(m*m*(1-C)**2,B*(1-p))]
 return None if any(t is None for t in terms) else sum(terms,F())-m-r*r-2*r*delta
for i,e in enumerate(rows):
 m,B=e['m'],e['B'];r=F(e['r']);mode=e['mode'];cap=F(e['cap']);p,a,A,C=map(F,e['primal']);t,xp,xm,z=map(F,e['dual']); l=(1+t)/2;y=l*xp+(1-l)*xm;w=(l*xp-(1-l)*xm+(m-1)*z)/m;lo,up=F(e['lower']),F(e['upper']); key=(m,B,str(r),mode)
 maxwidth=max(maxwidth,up-lo)
 def check(ok,kind,info):
  if not ok:bad.append({'row':i,'key':key,'kind':kind,'detail':str(info)})
 check(-1<=t<=1,'dual t',t);check(0<=a<=p<=1 and (B-1)*p>=a,'primal domain',(p,a))
 ww=list(map(F,e['weights']));aa=[tuple(map(F,v)) for v in e['actions']]
 check(len(ww)==len(aa) and sum(ww)==1 and min(ww)>=0,'mixture',ww)
 pp=sum((w0*v[0] for w0,v in zip(ww,aa)),F());ap=sum((w0*v[1] for w0,v in zip(ww,aa)),F());cost=sum((w0*v[2] for w0,v in zip(ww,aa)),F())
 check((pp,ap)==(p,a),'mixture point',(pp,ap,p,a));verts=vertices(actions(m,B,mode),cap);countvertices+=len(verts)
 if mode.startswith('mean'):
  # Check each stored action is dominated in cost by independently reconstructed actions at the same q.
  av=actions(m,B,mode)
  for pv,q,costv in aa:
   if pv==1:
    costs=[c for pp0,qq,c in av if pp0==1 and qq==q]
    check(bool(costs) and min(costs)<=costv,'action code cost',(q,costv,costs))
  check(cost<=cap,'budget',(cost,cap))
 elif mode=='zero':check(a==F(B-1,m)*p,'zero geometry',(p,a))
 elif mode=='one':check(max(F(),1-F(2*(m+1-B),m))*p<=a<=min(F(1),F(2*(B-1),m))*p,'one geometry',(p,a))
 # Explicit inclusion probabilities times branch output coefficients.
 b=p-a; c=1-p; M=(B-1)*p-a; coeff=[]
 for mass,numerator in [(a,A),(b,r-A),(a,C),(F(M,m-1),C),(F(B*c,m),1-C)]:
  if mass==0:
   coeff.append(F() if numerator==0 else None)
  else:coeff.append(mass*numerator/mass)
 if any(v is None for v in coeff):check(False,'unbiased missing branch',coeff)
 else:
  special=coeff[0]+coeff[1];zj=coeff[2]+coeff[4];other=coeff[3]+coeff[4]
  check((special,zj,other)==(r,F(1),F(1)),'unbiased axes',(special,zj,other))
 rv=[risk(m,B,r,p,a,A,C,d) for d in (-1,1)];check(all(v is not None for v in rv),'primal perspective',rv)
 if all(v is not None for v in rv):check(max(rv)==up,'upper',(rv,up))
 def dual(p0,a0):return 2*y*r+2*w*m-B*w*w-m-r*r-2*r*t+(-y*y-z*z*(B-1)+B*w*w)*p0+(-l*xp*xp-(1-l)*xm*xm+y*y+z*z)*a0
 calc=min(dual(p0,a0) for p0,a0 in verts);check(lo<=calc,'dual lower',(calc,lo));check(lo<=up,'interval',(lo,up))
 if lo>calc:
  maxover=max(maxover,lo-calc); affected.append({'key':key,'excess':str(lo-calc),'vertex':[str(x) for x in min(verts,key=lambda v:dual(*v))]})
 err=abs(float(up-lo)-e['width']);maxerr=max(maxerr,F.from_float(err));check(err<1e-12,'width',err)
 if r>=F(m,B-1):
  exact=F(m*m,B-1)-m;check(lo<=exact<=up,'threshold',(lo,exact,up))
 groups.setdefault((m,B,r),{})[mode]=(min(lo,calc),up)
sep=Counter();uncertain=Counter();equal=Counter()
for key,v in groups.items():
 for mode in ('one','mean1/8','mean1/2','full'):
  z0=v['zero'];cmp=v[mode]
  if cmp[1]<z0[0]:sep[mode]+=1
  elif z0[0]==z0[1]==cmp[0]==cmp[1]:equal[mode]+=1
  else:uncertain[mode]+=1
result={'certificates':len(rows),'families':len(groups),'modes':dict(Counter(e['mode'] for e in rows)),'polygon_vertices_evaluated':countvertices,'maximum_width_exact':str(maxwidth),'maximum_width_float':float(maxwidth),'max_stored_width_float_error':float(maxerr),'stored_lower_overstatements':len(affected),'maximum_lower_overstatement':float(maxover),'affected':affected,'strict_separation_from_zero':dict(sep),'exact_equal_intervals':dict(equal),'unresolved_interval_comparisons':dict(uncertain),'threshold_cases':sum(1 for e in rows if F(e['r'])>=F(e['m'],e['B']-1)),'counterexample_count':len(bad),'counterexamples':bad,'prior_diagnostic_correction':'The first audit incorrectly admitted c below group size as zero-cost actions and reported 33 false lower-bound discrepancies. This is corrected by restricting each c range to its group size through m.','limitations':['Huffman reconstruction uses the concentrated group partition, whose optimality is not independently proved here.','Unbiasedness checks follow the paper branch identities and do not enumerate all populations.']}
Path(__file__).with_name('unbiased_check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2))
