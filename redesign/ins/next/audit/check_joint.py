import json,csv,hashlib,tempfile,shutil,subprocess,sys,math
from pathlib import Path
from fractions import Fraction as F
P=Path(__file__).resolve().parent.parent; J=P/'joint'; rows=json.loads((J/'certificates.json').read_text(encoding='utf8')); table=list(csv.DictReader((J/'frontier.csv').open(newline='',encoding='utf8'))); failures=[]; details=[]
def qphi(u,b):
 u=min(F(b),u); j=u.numerator//u.denominator
 return 1-F(1,2**j)+(u-j)*F(1,2**(j+1))
def risk(m,B,r,p,a,A,C,d):
 terms=[((A+d*C)**2,a),((r-A)**2,p-a),((m-1)**2*C*C,(B-1)*p-a),(m*m*(1-C)**2,B*(1-p))]
 if any(den<=0 for _,den in terms):return None
 return sum((num/den for num,den in terms),F(0))-m-r*r-2*r*d
def dualmin(m,B,r,du,qmax):
 t,xp,xm,z=map(F,du); lam=(1+t)/2; y=lam*xp+(1-lam)*xm; w=(lam*xp-(1-lam)*xm+(m-1)*z)/m
 def f(p,a):return 2*y*r+2*w*m-B*w*w-m-r*r-2*r*t+(-y*y-z*z*(B-1)+B*w*w)*p+(-lam*xp*xp-(1-lam)*xm*xm+y*y+z*z)*a
 return min(f(0,0),f(1,1),f(1,1-qmax))
def close(x,y):return math.isclose(float(x),float(y),rel_tol=2e-14,abs_tol=1e-15)
assert len(rows)==len(table)==72
for i,(rec,line) in enumerate(zip(rows,table)):
 n,m,h,b=rec['n'],rec['m'],rec['h'],rec['b']; B=m+1-h; r,c=F(rec['r']),F(rec['c']); p,a,A,C=map(F,rec['point']); j=rec['j']; t=F(rec['t']); spent=F(rec['spent']); pmin=F(rec['pmin']); qmax=F(rec['qmax']); lo,hi=F(rec['lo']),F(rec['hi']); gaplo,gaphi=F(rec['gap_lo']),F(rec['gap_hi']); full=rec['full']; fl,fu=F(full['lo']),F(full['hi']); errors=[]
 def check(ok,label):
  if not ok:errors.append(label)
 K=2**b
 def tree(k):
  s=1-F(1,2**k); return F(h,m)*(1+K*s),F(k)+(b-k)*F(K*h,m)*s
 qj,lj=tree(j); qk,lk=tree(j+1); q=qj+t*(qk-qj); length=lj+t*(lk-lj)
 check(m==2**(3*n) and h==1 and r==F(1,2),'scaling parameters');check(0<=j<b and 0<=t<=1,'mix feasibility');check(0<p<1 and 0<a<p and (B-1)*p>a and 0<=C<=1,'point domain');check(q==1-a/p and spent==p*length and spent<=c and q<=1,'tree mixture / budget')
 v=[risk(m,B,r,p,a,A,C,d) for d in (-1,1)];check(None not in v and max(v)==hi,'upper risk')
 R0=(m+r)**2/B-m-r*r; p0=B*r/(m+r);check(0<pmin<=p0 and (p0-pmin)**2>=hi-R0,'pmin certificate')
 necessary=min(F(1),F(h,m)*(1+K*qphi(c/pmin,b)));check(0<=qmax<=1 and qmax>=necessary and q<=qmax,'qmax')
 check(-1<=F(rec['dual'][0])<=1 and lo<=dualmin(m,B,r,rec['dual'],qmax),'joint lower dual')
 fp,fa,fA,fC=map(F,full['primal']); fv=[risk(m,B,r,fp,fa,fA,fC,d) for d in (-1,1)];check(full['m']==m and full['B']==B and full['h']==h and F(full['r'])==r and full['bits']=='full','full identity');check(0<fa<fp<1 and (B-1)*fp>fa and None not in fv and max(fv)==fu,'full upper');check(-1<=F(full['dual'][0])<=1 and fl<=dualmin(m,B,r,full['dual'],F(1)) and fl<=fu,'full lower')
 check(gaplo==max(F(0),lo-fu) and gaphi==hi-fl and lo<=hi and gaplo<=gaphi,'gap')
 x=min(F(1,2),F(h*K,2**n)*qphi(c/r,math.ceil(float(c/r)))); limit=r*(x*x+(1-r)**2/x)-F(3,8);check(F(rec['x'])==x and F(rec['limit'])==limit,'limit')
 expected={'n':n,'m':m,'b':b,'c':str(c),'spent':spent,'shortest_j':j,'upper_mix':t,'gap_lo':gaplo,'gap_hi':gaphi,'scaled_lo':gaplo*2**(4*n),'scaled_hi':gaphi*2**(4*n),'limit_gap':limit}
 for key,val in expected.items():
  if key=='c':check(F(line[key])==F(val),'csv '+key)
  else:check(close(line[key],val),'csv '+key)
 if errors:failures.append({'row':i,'errors':errors})
 details.append({'row':i,'n':n,'b':b,'c':str(c),'errors':errors})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with tempfile.TemporaryDirectory(prefix='cave_joint_audit_') as tmp:
 base=Path(tmp)
 for name in ('joint.py','scaling.py'):shutil.copyfile(P/name,base/name)
 run=subprocess.run([sys.executable,str(base/'joint.py')],capture_output=True,text=True,timeout=300)
 reproduction={'exit_code':run.returncode,'stdout':run.stdout.strip(),'stderr':run.stderr[-2000:],'hashes':{}}
 if run.returncode==0:
  for name in ('certificates.json','frontier.csv'):
   old=sha(J/name); new=sha(base/'joint'/name); reproduction['hashes'][name]={'original':old,'regenerated':new,'equal':old==new}
 if run.returncode or any(not v['equal'] for v in reproduction['hashes'].values()):failures.append({'type':'temporary_regeneration','detail':reproduction})
out={'command':'python redesign/ins/next/audit/check_joint.py','method':'Fraction arithmetic for tree mixture, budgets, endpoint risks, pmin, piecewise-linear phi bound, dual triangle vertices, full certificates, positive interval gaps and scaling. CSV checked with 2e-14 relative / 1e-15 absolute float tolerance. Independent calculations do not call project implementation; a separate temporary-directory subprocess reruns copies of joint.py and scaling.py solely for reproducibility SHA comparison.','row_count':len(rows),'strict_positive':sum(F(x['gap_lo'])>0 for x in rows),'counterexample_count':len(failures),'counterexamples':failures,'regeneration':reproduction,'rows':details}
(P/'audit/joint_check.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps({k:out[k] for k in ('row_count','strict_positive','counterexample_count','regeneration')}));print('sample failures',failures[:2])

