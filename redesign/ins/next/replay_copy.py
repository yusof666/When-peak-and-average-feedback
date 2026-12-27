"""Replay retained summaries from six independently obtained UCI archives.

Run in an extracted replication copy: python replay_copy.py /path/to/uci_archives
All computation and intermediate files are confined to a new temporary directory.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import csv,hashlib,json,math,shutil,sys,tempfile
from pathlib import Path

BASE=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def check_summary(a,b,path,failures):
 if isinstance(a,dict) and isinstance(b,dict):
  for key in sorted(set(a)|set(b)):
   if key=='npz_sha256':continue
   if key not in a or key not in b:failures.append(path+'/'+key+': key missing')
   else:check_summary(a[key],b[key],path+'/'+key,failures)
 elif isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
  if len(a)!=len(b):failures.append(path+': length mismatch');return
  for i,(x,y) in enumerate(zip(a,b)):check_summary(x,y,path+'/'+str(i),failures)
 else:
  try:
   x,y=float(a),float(b)
   if math.isfinite(x) and math.isfinite(y):
    if abs(x-y)>1e-8*max(1,abs(x),abs(y)):failures.append(path+': numeric mismatch')
    return
  except (TypeError,ValueError):pass
  if a!=b:failures.append(path+': value mismatch')

def main():
 if len(sys.argv)!=2:raise SystemExit('Usage: python replay_copy.py /directory/containing/six/uci*.zip')
 origin=Path(sys.argv[1]).expanduser().resolve()
 codes=json.loads((BASE/'replay_code_sha256.json').read_text(encoding='utf8'))
 for name,expected in codes.items():
  if sha(BASE/name)!=expected:raise RuntimeError('Code/catalog hash mismatch: '+name)
 entries=[]
 for catalog in ('sources.json','extra_sources.json','stream_sources.json'):entries.extend(json.loads((BASE/catalog).read_text(encoding='utf8')))
 if len(entries)!=6 or len({x['id'] for x in entries})!=6:raise RuntimeError('Expected six distinct source records')
 for item in entries:
  path=origin/('uci'+item['id']+'.zip')
  if not path.is_file() or sha(path)!=item['sha256'] or path.stat().st_size!=item['bytes']:raise RuntimeError('Source archive missing or mismatched: '+path.name)
 print('Verified six source archives and '+str(len(codes))+' code/catalog hashes.',flush=True)
 import numpy as np
 from threadpoolctl import threadpool_limits
 with tempfile.TemporaryDirectory(prefix='ins-measurement-replay-') as tmp:
  work=Path(tmp)/'next';work.mkdir();(work/'raw').mkdir();(work/'test').mkdir();(work/'stream').mkdir()
  for name in codes:shutil.copy2(BASE/name,work/name)
  for item in entries:shutil.copy2(origin/('uci'+item['id']+'.zip'),work/'raw'/('uci'+item['id']+'.zip'))
  sys.path.insert(0,str(work));import telemetry,analysis,stream_v3
  fails=[]; compared=[]
  with threadpool_limits(limits=1):
   for src in ('501','374','360','235'):
    for cost in ((1,) if src=='235' else (1,2)):
     label=src+'_cost'+str(cost);print('Recomputing '+label,flush=True)
     telemetry.evaluate(src,'test',cost)
     check_summary(json.loads((BASE/'test'/(label+'.json')).read_text()),json.loads((work/'test'/(label+'.json')).read_text()),label,fails);compared.append(label+'.json')
   print('Recomputing paired block comparisons',flush=True);analysis.run(work/'test')
   with (BASE/'test/comparisons.csv').open(newline='',encoding='utf8') as f:old=list(csv.DictReader(f))
   with (work/'test/comparisons.csv').open(newline='',encoding='utf8') as f:new=list(csv.DictReader(f))
   check_summary(old,new,'comparisons.csv',fails);compared.append('comparisons.csv')
   stream_v3.OUT=work/'stream'
   for name in ('Chengdu','Guangzhou','Shanghai','Shenyang','SML'):
    print('Recomputing '+name,flush=True); now=stream_v3.run(name)
    check_summary(json.loads((BASE/'stream'/(name+'.json')).read_text()),now,'stream/'+name,fails);compared.append('stream/'+name+'.json')
  print(json.dumps({'compared_summaries':len(compared),'files':compared,'tolerance':'1e-8 * max(1, |a|, |b|)','differences':len(fails),'first_differences':fails[:30]}),flush=True)
  if fails:raise SystemExit(1)
if __name__=='__main__':main()

