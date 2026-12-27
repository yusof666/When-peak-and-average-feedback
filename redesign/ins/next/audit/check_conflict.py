import json,hashlib,tempfile,shutil,subprocess,sys
from fractions import Fraction as F
from pathlib import Path
P=Path(__file__).resolve().parent.parent; path=P/'joint/conflict.json';rows=json.loads(path.read_text(encoding='utf-8'));bad=[];details=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def risk(m,p,a,A,C,d):
 r=F(1,2);terms=[((A+d*C)**2,a),((r-A)**2,p-a),((m-1)**2*C*C,(m-1)*p-a),(m*(1-C)**2,1-p)]
 if any(v<=0 for _,v in terms):return None
 return sum((x/y for x,y in terms),F())-m-r*r-2*r*d
def dual(m,vals,q,zero=False):
 t,xp,xm,z=map(F,vals);l=(1+t)/2;y=l*xp+(1-l)*xm;w=(l*xp-(1-l)*xm+(m-1)*z)/m;r=F(1,2);B=m
 def f(p,a):return 2*y*r+2*w*m-B*w*w-m-r*r-2*r*t+(-y*y-z*z*(B-1)+B*w*w)*p+(-l*xp*xp-(1-l)*xm*xm+y*y+z*z)*a
 vertices=[(F(0),F(0)),(F(1),F(m-1,m))] if zero else [(F(0),F(0)),(F(1),F(1)),(F(1),1-q)]
 return min(f(p,a) for p,a in vertices)
for row in rows:
 n,m,b=row['n'],row['m'],row['b'];K=2**b;r=F(1,2);p,a,A,C=map(F,row['point']);c=F(row['c']);mix=F(row['mix']);target=F(row['target']);pmin=F(row['pmin']);qmax=F(row['qmax']);lo=F(row['lo']);zero=row['zero'];full=row['full'];errors=[]
 def check(cond,key):
  if not cond:errors.append(key)
 check(m==2**(3*n) and b==n-1,'parameters');check(0<p<1 and 0<a<p and (m-1)*p>a,'point feasibility')
 check(p==m*r/(m+r) and C==(m-1)*p/(m-p) and a==p*(1-F(K,m)) and A*C==a*r,'coefficients')
 check(K<=m and 1-a/p==F(K,m) and b==n-1,'hard-only equally long code')
 check(mix==F(K-1,m-1) and 1-a/p==(1-mix)/m+mix and c==p*mix*3*n,'mean-only mixture and budget')
 vals=[risk(m,p,a,A,C,d) for d in (-1,1)];check(None not in vals and vals[0]==vals[1]==target,'target risk')
 for name,cert in [('zero',zero),('full',full)]:
  pp,aa,AA,CC=map(F,cert['primal']);dv=cert['dual'];l,h=F(cert['lo']),F(cert['hi']);values=[risk(m,pp,aa,AA,CC,d) for d in (-1,1)]
  check(cert['m']==m and cert['B']==m and cert['h']==1 and F(cert['r'])==r and cert['bits']==(0 if name=='zero' else 'full'),name+' identity')
  check(0<aa<pp<1 and (m-1)*pp>aa and (name!='zero' or aa==F(m-1,m)*pp),name+' feasibility')
  check(None not in values and max(values)==h,name+' upper')
  check(-1<=F(dv[0])<=1 and l<=dual(m,dv,F(1),name=='zero') and l<=h,name+' lower')
 R0=(m+r)**2/m-m-r*r;check(0<pmin<=p and (p-pmin)**2>=F(zero['hi'])-R0,'pmin')
 check(c/pmin<1 and qmax==(1+K*c/(2*pmin))/m and qmax<=1,'qmax phi')
 check(-1<=F(row['dual'][0])<=1 and lo<=dual(m,row['dual'],qmax),'joint lower')
 check(lo<=F(zero['hi']) and F(full['lo'])<=target,'intervals');check(F(row['separation'])==lo-target and lo>target,'strict separation')
 denom=F(zero['hi'])-F(full['lo']);check(denom>0 and F(row['relative_floor'])==(lo-F(full['hi']))/denom,'relative floor')
 if errors:bad.append({'n':n,'errors':errors})
 details.append({'n':n,'b':b,'errors':errors,'separation':float(lo-target),'relative_floor':float(F(row['relative_floor']))})
with tempfile.TemporaryDirectory(prefix='ins_conflict_') as t:
 temp=Path(t)
 for name in ('conflict.py','joint.py','scaling.py'):shutil.copyfile(P/name,temp/name)
 run=subprocess.run([sys.executable,'-B',str(temp/'conflict.py')],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=300)
 match=run.returncode==0 and sha(temp/'joint/conflict.json')==sha(path)
 reproduction={'exit_code':run.returncode,'original_sha256':sha(path),'regenerated_sha256':sha(temp/'joint/conflict.json') if run.returncode==0 else None,'equal':match,'stderr_tail':run.stderr[-1000:]}
 if not match:bad.append({'reproduction':reproduction})
out={'rows':len(rows),'strict_separations':sum(F(x['separation'])>0 for x in rows),'counterexample_count':len(bad),'counterexamples':bad,'reproduction':reproduction,'details':details,'method':'Independent Fraction arithmetic; risk endpoints, feasible hard and mean constructions, qmax and dual vertex bound, zero/full certificates and separation ratio. Separately reruns copies in a temporary directory without solver.'}
Path(__file__).with_name('conflict_check.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out,indent=2))
