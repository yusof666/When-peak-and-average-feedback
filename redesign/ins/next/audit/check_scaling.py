import json
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
P=Path(__file__).resolve().parent; rows=json.loads((P.parent/'results/scaling.json').read_text(encoding='utf8')); out=[]; groups={}; fails=[]; zero=[]
def ratio(n,d):
 if d==0:return F(0) if n==0 else None
 return n/d if d>0 else None
for i,row in enumerate(rows):
 m,B,h=row['m'],row['B'],row['h']; r=F(row['r']); bits=row['bits']; p,a,A,C=map(F,row['primal']); t,xp,xm,z=map(F,row['dual']); lo,hi=F(row['lo']),F(row['hi']); err=[]
 def check(ok,msg):
  if not ok:err.append(msg)
 check(h==m+1-B,'h');check(-1<=t<=1,'dual t');check(0<=a<=p<=1 and (B-1)*p>=a,'domain')
 qlo,qhi=(F(0),F(1)) if bits=='full' else (max(F(0),1-F(2**bits*(m-h),m)),min(F(1),F(2**bits*h,m)))
 check((1-qhi)*p<=a<=(1-qlo)*p,'bit geometry')
 def primal(d):
  terms=[ratio((A+d*C)**2,a),ratio((r-A)**2,p-a),ratio((m-1)**2*C*C,(B-1)*p-a),ratio(m*m*(1-C)**2,B*(1-p))]
  return None if None in terms else sum(terms,F(0))-m-r*r-2*r*d
 risk=[primal(-1),primal(1)];check(None not in risk,'primal singular');
 if None not in risk:check(max(risk)==hi,'upper')
 ell=(1+t)/2; y=ell*xp+(1-ell)*xm; w=(ell*xp-(1-ell)*xm+(m-1)*z)/m
 def dual(PP,AA):return 2*y*r+2*w*m-B*w*w-m-r*r-2*r*t+(-y*y-z*z*(B-1)+B*w*w)*PP+(-ell*xp*xp-(1-ell)*xm*xm+y*y+z*z)*AA
 dualmin=min(dual(PP,AA) for PP,AA in [(F(0),F(0)),(F(1),1-qlo),(F(1),1-qhi)])
 check(lo<=dualmin,'lower');check(lo<=hi,'interval')
 S=(B-1)*p; M=S-a; denom=[p,B-p,B,1-p,S,a,M,p-a,C]
 identity=None
 if all(denom):
  C0=S/(B-p); e=A*C/a-r; R0=(m+r)**2/B-m-r*r
  rhs=r*r/p+F(m*m,1)/(B-p)-(m+r)**2/B+F(m*m,1)*(B-p)*(C-C0)**2/(S*B*(1-p))+C*C*(S-m*a)**2/(a*M*S)+p*a*(e+r*(p-C)/p)**2/((p-a)*C*C)+2*abs(e)
  identity=(hi-R0==rhs);check(identity,'identity')
 else:zero.append({'row':i,'zero_factors':[name for name,val in zip(['p','B-p','B','1-p','S','a','M','p-a','C'],denom) if val==0]})
 if err:fails.append({'row':i,'m':m,'B':B,'r':str(r),'bits':bits,'errors':err})
 key=(m,B,str(r));groups.setdefault(key,{})[str(bits)]=(lo,hi)
 out.append({'row':i,'m':m,'B':B,'h':h,'r':str(r),'bits':bits,'q_bounds':[str(qlo),str(qhi)],'dual_min':str(dualmin),'identity_verified':identity,'errors':err})
counts={}; details={}
for b in ('0','1','2'):
 strict=[]; unclear=[]
 for key,g in groups.items():
  if b not in g or 'full' not in g:unclear.append({'key':key,'reason':'missing row'});continue
  if g[b][0]>g['full'][1]:strict.append(key)
  else:unclear.append({'key':key,'reason':'intervals not strictly separated'})
 counts[b]=len(strict);details[b]={'strict_keys':strict,'not_strict_keys':unclear}
result={'command':'python redesign/ins/next/audit/check_scaling.py','method':'All arithmetic fractions. q bounds applied as homogeneous inequalities at p=0. Upper computed from two endpoint agreement signs with closed perspective convention. Dual evaluated on three vertices of allowable (p,a) triangle; recorded lower may be conservative. Identity checked exactly where all displayed denominators nonzero. A strict separation means finite-bit lower > full upper, not merely point estimates.','rows_checked':len(rows),'families':len(groups),'counterexample_count':len(fails),'counterexamples':fails,'identity_verified_count':sum(x['identity_verified'] is True for x in out),'identity_undefined_count':len(zero),'identity_undefined':zero,'strictly_worse_than_full_by_bits':counts,'separation_details':details,'rows':out}
(P/'scaling_check.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps({k:result[k] for k in ('rows_checked','families','counterexample_count','identity_verified_count','identity_undefined_count','strictly_worse_than_full_by_bits')})); print('first failures',fails[:3])
