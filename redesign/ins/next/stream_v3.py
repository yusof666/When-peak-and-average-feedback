"""Fresh, delayed bandit-feedback replay. Run with --lock then --run."""
from datetime import datetime,timedelta
from itertools import combinations
from pathlib import Path
from hashlib import sha256
import json,sys,csv,zipfile,io,subprocess,math
import numpy as np
from threadpoolctl import threadpool_limits
from telemetry import ROOT,pairs,forest,features,calendar,SEED

RUNS=128
CITY=('Chengdu','Guangzhou','Shanghai','Shenyang')
OUT=ROOT/'stream'
HASHES=['stream_v3.py','stream_time.md','stream_freeze_v2.json','stream_v2.py','stream_io.md','stream_sources.json','stream_plan.md','stream.py','telemetry.py',
        'observability.md','requirements.txt','fetch_stream.py']


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load(name):
    key='274' if name=='SML' else '394'
    source=ROOT/'raw'/f'uci{key}.zip'
    assert sha(source)==next(s['sha256'] for s in json.loads((ROOT/'stream_sources.json').read_text()) if s['id']==key)
    if key=='274':
        parts=[]
        cols=[14,15,16]
        with zipfile.ZipFile(source) as z:
            for member in ('NEW-DATA-1.T15.txt','NEW-DATA-2.T15.txt'):
                rows=[line.split() for line in z.read(member).decode().splitlines() if line and not line.startswith('#')]
                dt=[datetime.strptime(' '.join(row[:2]),'%d/%m/%Y %H:%M') for row in rows]
                assert all((b-a).total_seconds() in (900,1800) for a,b in zip(dt,dt[1:]))
                indexed=dict(zip(dt,rows))
                rows=[indexed.get(dt[0]+timedelta(minutes=15*i),['NA']*24)
                      for i in range(1+int((dt[-1]-dt[0]).total_seconds()/900))]
                parts.append((dt[0],np.array([[float(row[j]) if row[j]!='NA' else np.nan for j in cols] for row in rows])))
        start,first=parts[0]
        origin,second=parts[1]
        step=4
        a=int(.7*len(first))
        block=[(first[:a],start),(first[a:],start+timedelta(minutes=15*a)),(second,origin)]
    else:
        start=datetime(2013,1,1)
        with zipfile.ZipFile(source) as z:
            rar=z.read('FiveCitiePMData.rar')
        seekable=ROOT/'raw'/'394.rar'
        if not seekable.exists(): seekable.write_bytes(rar)
        assert seekable.read_bytes()==rar
        buf=subprocess.check_output(['tar.exe','-xOf',str(seekable),name+'PM20100101_20151231.csv'])
        rows=list(csv.DictReader(io.StringIO(buf.decode())))
        cols=[key for key in rows[0] if key.startswith('PM_')]
        assert len(cols)==3
        rows=[r for r in rows if int(r['year'])>=2013]
        assert len(rows)==3*8760
        assert all(datetime(*(int(row[key]) for key in ('year','month','day','hour')))==start+timedelta(hours=i)
                   for i,row in enumerate(rows))
        v=np.asarray([[float(row[j]) if row[j] not in ('NA','') else np.nan for j in cols] for row in rows])
        step=1
        block=[(v[i*8760:(i+1)*8760],datetime(2013+i,1,1)) for i in range(3)]
    mu=np.nanmean(block[0][0],0)
    sd=np.nanstd(block[0][0],0)
    assert np.all(sd>0)
    groups=[]
    for part,(v,origin) in enumerate(block):
        pos,x,y,possible=pairs((v-mu)/sd,0,len(v),step,part<2)
        groups.append((x,y,calendar(origin,pos,step),pos,possible))
    return groups,mu,sd


def update(logw,adv,q,act,revealed,eta):
    # One bounded payoff per run. No access to counterfactual current readings.
    gain=eta*revealed/q[np.arange(RUNS),act]
    logw+=(adv[None,:]==act[:,None])*gain[:,None]
    logw-=logw.max(1,keepdims=True)


def bandit(advice,observe,horizon):
    T,N=advice.shape
    gamma=min(.5,math.sqrt(2*math.log(N)/((math.e-1)*horizon)))
    eta=gamma/2
    # Independent seeds, one uniform per round and run.
    uniforms=np.column_stack([np.random.default_rng(SEED+s).random(T) for s in range(RUNS)])
    logw=np.zeros((RUNS,N))
    choices=np.empty((T,RUNS),dtype=np.int8)
    chance=np.empty((T,RUNS))
    for t,adv in enumerate(advice):
        weights=np.exp(logw)
        p=weights@adv/weights.sum(1)
        prob=(1-gamma)*p+gamma/2
        q=np.column_stack((1-prob,prob))
        act=(uniforms[t]<prob).astype(np.int8)
        choices[t]=act
        chance[t]=prob
        update(logw,adv,q,act,observe(t,act),eta)
    bound=math.log(N)/eta+(math.e-2)*eta*2*T+gamma*T
    return choices,chance,gamma,bound


def run(name):
    batch,mu,sd=load(name)
    tx,ty,_,_,_=batch[0]
    cx,cy,ct,_,_=batch[1]
    x,y,clock,pos,H=batch[2]
    mean=forest(128,12).fit(features(tx),ty-tx)
    residual=cy-cx-mean.predict(features(cx))
    calibration=residual**2
    forecast=x+mean.predict(features(x))
    gate=forest(128,24).fit(features(cx),calibration)
    cal=gate.predict(features(cx))
    predicted=gate.predict(features(x))
    timed=forest(128,24).fit(ct,calibration).predict(clock)
    anchor=int(calibration.mean(0).argmax())
    value=lambda pair:cal[:,pair].max(1).sum()
    alt=max([j for j in range(3) if j!=anchor],key=lambda j:value([anchor,j]))
    pair=[anchor,alt]
    rawpair=list(max(combinations(range(3),2),key=lambda p:value(list(p))))
    V=max(1e-8,float(np.quantile(calibration[:,pair],.95)))
    T=len(pos)
    advice=np.column_stack((np.zeros(T,dtype=int),np.ones(T,dtype=int),
                            predicted[:,pair].argmax(1),timed[:,pair].argmax(1)))
    ids=np.asarray(pair)
    def observe(t,arm):
        j=ids[arm]
        return np.minimum(1.,(y[t,j]-forecast[t,j])**2/V)
    actions,prob,gamma,bound=bandit(advice,observe,H)
    base,base_p,_,_=bandit(advice[:,:2],observe,H)
    # End of online phase. Only the offline evaluator sees full outcomes.
    squared=(y-forecast)**2
    pay=np.minimum(1,squared/V)
    def score(chosen):
        chosen=np.asarray(chosen).reshape(T,-1)
        e=np.take_along_axis(squared,chosen,1)
        reward=np.take_along_axis(pay,chosen,1)
        risk=(squared.sum(1,keepdims=True)-e)/3
        return float(risk.mean()),float(reward.mean()),float(risk.mean(0).std())
    policies={key:ids[advice[:,j]] for j,key in enumerate(['fixed','alternative','gate','clock'])}
    policies.update(exp4=ids[actions],exp3=ids[base],full=predicted.argmax(1),
                    unanchored=np.array(rawpair)[predicted[:,rawpair].argmax(1)])
    means={k:score(a) for k,a in policies.items()}
    best=max(v[1] for k,v in means.items() if k in ('fixed','alternative','gate','clock'))
    tail=float(np.maximum(0,squared[:,pair].max(1)-V).mean())
    meta=dict(name=name,step=4 if name=='SML' else 1,mu=mu.tolist(),sd=sd.tolist(),
              pairs=[len(p[0]) for p in batch],available=[p[-1] for p in batch],
              menu=pair,unanchored=rawpair,runs=RUNS,horizon=H,gamma=gamma,clip=V,
              columns=['raw_mse','mean_clipped_reward','sd_mse_across_randomized_runs'],
              values=means,regret=best-means['exp4'][1],theory=bound/T,tail=tail,
              raw_bound=(V*bound/T+tail)/3)
    np.savez_compressed(OUT/(name+'.npz'),pos=pos,forecast=forecast,y=y,advice=advice,actions=actions,
                        chance=prob,base=base,base_chance=base_p,predicted=predicted,timed=timed,
                        calibration=calibration,cal=cal)
    print(name,T,[(k,round(v[0],6)) for k,v in means.items()],flush=True)
    return meta


if __name__=='__main__':
    lock=ROOT/'stream_freeze_v3.json'
    now={f:sha(ROOT/f) for f in HASHES}
    now.update({f'stream/{c}.{ext}':sha(OUT/(c+'.'+ext)) for c in CITY for ext in ['json','npz']})
    if sys.argv[1:]==['--lock']:
        assert not (OUT/'SML.json').exists()
        with lock.open('x') as f:
            json.dump(dict(time=datetime.now().astimezone().isoformat(),files=now),f,indent=2)
        print(sha(lock))
    else:
        assert sys.argv[1:]==['--run'] and json.loads(lock.read_text())['files']==now
        OUT.mkdir(exist_ok=True)
        with threadpool_limits(limits=1):
            for tag in CITY+('SML',):
                result=OUT/(tag+'.json')
                if not result.exists():
                    assert not result.with_suffix('.npz').exists()
                    report=run(tag)
                    report['npz_sha256']=sha(result.with_suffix('.npz'))
                    result.write_text(json.dumps(report,indent=2)+'\n')
