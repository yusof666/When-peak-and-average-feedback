"""Two-snapshot delayed packet replay. Pilot sees x only. All current observations
arrive together after the decision. No model or loss lookup uses future y.
"""
from pathlib import Path
from datetime import datetime, timedelta
from itertools import combinations
from hashlib import sha256
import csv, io, json, zipfile
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.covariance import LedoitWolf
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
SRC={'501':(35064,1,4,7),'374':(19735,6,3,3),'360':(9357,1,3,7),'235':(34587,1,2,7)}
SEED=20261227


def read_table(src,stop):
    path=ROOT/'raw'/f'uci{src}.zip'
    catalog='sources.json' if src in ('501','374') else 'extra_sources.json'
    digest=next(i for i in json.loads((ROOT/catalog).read_text()) if i['id']==src)['sha256']
    assert sha256(path.read_bytes()).hexdigest()==digest
    def lines(f):
        return csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig',newline=''))
    actual=[]
    with zipfile.ZipFile(path) as z:
        if src=='501':
            start=datetime(2013,3,1)
            raw=io.BytesIO(z.read('PRSA2017_Data_20130301-20170228.zip'))
            with zipfile.ZipFile(raw) as q:
                files=sorted(f for f in q.namelist() if f.endswith('.csv'))
                assert len(files)==12
                names=[]
                for f in files:
                    col=[]
                    with q.open(f) as h:
                        for i,row in enumerate(lines(h)):
                            if i>=stop: break
                            dt=datetime(*(int(row[key]) for key in ('year','month','day','hour')))
                            assert dt==start+timedelta(hours=i)
                            if i==0: names.append(row['station'])
                            col.append(float(row['PM2.5']) if row['PM2.5']!='NA' else np.nan)
                    actual.append(col)
            table=np.array(actual).T
        elif src=='360':
            start=datetime(2004,3,10,18)
            with z.open('AirQualityUCI.csv') as h:
                header=h.readline().decode().split(';')
                cols=[j for j,name in enumerate(header) if name.startswith('PT08.')]
                names=[header[j] for j in cols]
                for i,line in enumerate(h):
                    if i>=stop: break
                    row=line.decode().strip().replace(',','.').split(';')
                    assert datetime.strptime(' '.join(row[:2]),'%d/%m/%Y %H.%M.%S')==start+timedelta(hours=i)
                    actual.append([float(row[j]) if float(row[j])!=-200 else np.nan for j in cols])
            table=np.array(actual)
        elif src=='235':
            start=datetime(2006,12,16,17,24)
            with z.open('household_power_consumption.txt') as h:
                names=h.readline().decode().strip().split(';')[-3:]
                values=np.empty((stop*60,3))
                for i,line in enumerate(h):
                    if i>=stop*60: break
                    row=line.strip().split(b';')
                    if i%60==0:
                        assert datetime.strptime(b' '.join(row[:2]).decode(),'%d/%m/%Y %H:%M:%S')==start+timedelta(minutes=i)
                    values[i]=[float(x) if x not in (b'?',b'') else np.nan for x in row[-3:]]
            assert i>=stop*60-1
            table=values.reshape(stop,60,3).sum(1)
        else:
            names=['T'+str(i) for i in range(1,10) if i!=6]
            with z.open('energydata_complete.csv') as h:
                for i,row in enumerate(lines(h)):
                    if i>=stop: break
                    dt=datetime.fromisoformat(row['date'])
                    if not i: start=dt
                    assert dt==start+timedelta(minutes=i*10)
                    actual.append([float(row[k]) for k in names])
            table=np.array(actual)
    assert table.shape==(stop,len(names)) and len(set(names))==len(names)
    return table,start,names


def pairs(table,left,right,step,dense=False):
    ids=np.arange(left,right-step,dtype=int)
    if not dense:
        ids=ids[ids%(2*step)==0]
    valid=np.isfinite(table[ids]).all(1)&np.isfinite(table[ids+step]).all(1)
    pos=ids[valid]
    return pos,table[pos],table[pos+step],len(ids)


def features(x):
    spread=x-x.mean(1,keepdims=True)
    return np.column_stack((x,spread,np.abs(spread),x.mean(1),x.std(1),np.ptp(x,axis=1)))


def forest(trees,leaf):
    return ExtraTreesRegressor(n_estimators=trees,min_samples_leaf=leaf,max_features=.8,
                               random_state=SEED,n_jobs=1)


def correction(cov,sets):
    # With pilot x, reconstruct the residual of y from the actually selected entries.
    m=cov.shape[0]
    A=[]
    for items in sets:
        obs=np.asarray(items)
        K=np.linalg.solve(cov[np.ix_(obs,obs)],cov[obs,:]).T
        K[obs]=np.eye(len(obs))
        mat=np.eye(m)
        mat[:,obs]-=K
        A.append(mat)
    return np.array(A)


def actual_loss(e,A):
    # Equivalent to the squared norm after conditional linear reconstruction.
    m=e.shape[1]
    Q=(A.transpose(0,2,1)@A).reshape(len(A),-1)
    E=(e[:,:,None]*e[:,None,:]).reshape(len(e),-1)
    return np.maximum(E@Q.T/m,0)


def choose_book(P,sets,b,lag=0):
    # Exact pair search. Every two-mask codeword uses k ordinary packets.
    k=sets.shape[1]
    if b==0 or lag==k:
        return [int(P.sum(0).argmin())]
    best=np.inf
    masks=[set(row) for row in sets]
    pair=None
    for i in range(P.shape[1]-1):
        js=[j for j in range(i+1,P.shape[1]) if len(masks[i]&masks[j])>=lag]
        if not js: continue
        z=np.minimum(P[:,i,None],P[:,js]).sum(0)
        j=int(z.argmin())
        if z[j]<best:
            best=float(z[j])
            pair=[i,js[j]]
    assert pair is not None
    if b==1:
        return pair
    assert lag==0
    return greedy(P,2**b,pair)


def greedy(P,size,chosen=None):
    out=list(chosen or [])
    while len(out)<min(size,P.shape[1]):
        costs=np.minimum(P,P[:,out].min(1,keepdims=True)).sum(0) if out else P.sum(0)
        costs[out]=np.inf
        out.append(int(costs.argmin()))
    return out


def skip_branch(cx,cy,x,y,B):
    # No archive. Only B current values may be used to estimate BOTH times.
    # Fit one multivariate affine regressor per candidate on calibration.
    m=x.shape[1]
    best=None
    for subset in combinations(range(m),B):
        ids=list(subset)
        z=np.column_stack([np.ones(len(cy)),cy[:,ids]])
        coef=np.linalg.lstsq(z,cx+cy,rcond=None)[0]
        val=np.square(cx+cy-z@coef).mean()
        if best is None or val<best[0]:
            best=(val,ids,coef)
    val,ids,coef=best
    prediction=np.column_stack([np.ones(len(y)),y[:,ids]])@coef
    return np.square(x+y-prediction).mean(1),ids,float(val),coef


def predict_index(score,book):
    return np.array(book)[score[:,book].argmin(1)]


def select(cost,idx):
    return cost[np.arange(len(cost)),idx]


def calendar(start,t,step):
    hours=start.hour+t/step
    h=2*np.pi*hours/24
    weekday=2*np.pi*((hours//24+start.weekday())%7)/7
    return np.column_stack((np.cos(h),np.sin(h),np.cos(weekday),np.sin(weekday)))


def point_greedy(cx,e,x,cov,sets):
    # Greedily add a sensor using the predicted conditional second moment.
    # Only delayed pilot measurements enter the decision.
    m=x.shape[1]
    xx=(e[:,:,None]*e[:,None,:]).reshape(len(e),-1)
    moment=forest(128,24).fit(features(cx),xx).predict(features(x))
    selected=np.zeros((len(x),m),dtype=bool)
    for k in range(1,sets.shape[1]+1):
        candidates=np.array(list(combinations(range(m),k)))
        A=correction(cov,candidates)
        Q=(A.transpose(0,2,1)@A).reshape(len(A),-1)
        mask=np.zeros((len(candidates),m),dtype=bool)
        mask[np.arange(len(candidates))[:,None],candidates]=True
        scores=moment@Q.T
        scores[selected.astype(int)@mask.T<k-1]=np.inf
        ids=scores.argmin(1)
        selected=mask[ids]
    assert np.array_equal(candidates,sets)
    return ids


def evaluate(src,stage,archive_cost=1):
    N,step,B,block=SRC[src]
    k=B-archive_cost
    left=int(N*.5)
    split=int(N*.7)
    # Before freezing, only the first 70% can enter this function.
    if stage=='dev':
        cal_end=int(N*.62)
        right=split
    elif stage=='test':
        cal_end=split
        right=N
    else:
        raise ValueError(stage)
    raw,start,names=read_table(src,right)
    mu=np.nanmean(raw[:left],axis=0)
    sd=np.nanstd(raw[:left],axis=0)
    table=(raw-mu)/sd
    t0,tx,ty,n0=pairs(table,0,left,step,True)
    t1,cx,cy,n1=pairs(table,left,cal_end,step,True)
    t2,x,y,n2=pairs(table,cal_end,right,step)
    assert t0[-1]+step<t1[0] and t1[-1]+step<t2[0]
    assert np.all(np.diff(t2)>=2*step)
    m=len(names)
    assert k>0
    sets=np.array(list(combinations(range(m),k)),dtype=int)
    rng=np.random.default_rng(SEED)
    reg=forest(128,12).fit(features(tx),ty-tx)
    mc=cx+reg.predict(features(cx))
    mt=x+reg.predict(features(x))
    e=cy-mc
    cov=LedoitWolf(assume_centered=True).fit(e).covariance_
    A=correction(cov,sets)
    cost=actual_loss(e,A)
    # Empirical counterpart of the omission game. Predict each mask's loss, not y.
    # Multi-output trees share a partition across all candidate masks.
    gate=forest(128,24).fit(features(cx),cost)
    train_score=gate.predict(features(cx))
    test_score=gate.predict(features(x))
    idx={}
    books={}
    def assign(key,book,score=test_score):
        books[key]=list(map(int,book))
        idx[key]=predict_index(score,book)
    static=int(cost.mean(0).argmin())
    assign('fixed',[static])
    assign('covariance',[int(np.einsum('kij,jl,kil->k',A,cov,A).argmin())])
    def information(s):
        ids=list(s)
        other=[j for j in range(m) if j not in ids]
        return sum(np.linalg.slogdet(cov[np.ix_(v,v)])[1] for v in (ids,other))
    assign('mutual_info',[int(np.argmax([information(s) for s in sets]))])
    idx['point_greedy']=point_greedy(cx,e,x,cov,sets)
    calendar_gate=forest(128,24).fit(calendar(start,t1,step),cost)
    idx['clock']=calendar_gate.predict(calendar(start,t2,step)).argmin(1)
    joint_c=np.column_stack([features(cx),calendar(start,t1,step)])
    joint_x=np.column_stack([features(x),calendar(start,t2,step)])
    timed=forest(128,24).fit(joint_c,cost)
    assign('clock_book',choose_book(timed.predict(joint_c),sets,1),timed.predict(joint_x))
    assign('score_fixed',choose_book(train_score,sets,0))
    for b in (1,2,3):
        assign('book'+str(b),choose_book(train_score,sets,b))
    assign('full',range(len(sets)))
    assign('greedy',greedy(train_score,2))
    for lag in range(1,k+1):
        assign('delay'+str(lag),choose_book(train_score,sets,1,lag))
    # Unsupervised prototype baseline, trained with the same calibration losses.
    cluster=KMeans(2,n_init=16,random_state=SEED).fit(features(cx))
    book=[int(cost[cluster.labels_==j].mean(0).argmin()) for j in range(2)]
    books['cluster']=book
    idx['cluster']=np.array(book)[cluster.predict(features(x))]
    assign('cluster_rerank',book)
    # Large pilot magnitude is a supervised blind spot if change is unpredictable.
    hot=lambda u:-np.abs(u[:,sets]).sum(2)
    tag=choose_book(hot(cx),sets,1)
    assign('magnitude',tag,hot(x))
    # Distinct iid random pairs, all ranked by the same predictor.
    draws=[rng.choice(len(sets),2,replace=False).tolist() for _ in range(32)]
    random_idx=np.stack([predict_index(test_score,p) for p in draws],axis=1)
    # Only after all pilot-dependent decisions are fixed, read the current outcomes.
    costs=actual_loss(y-mt,A)
    loss={key:select(costs,val) for key,val in idx.items()}
    loss['random']=np.mean(np.take_along_axis(costs,random_idx,axis=1),axis=1)
    loss['skip'],skipids,skip_cal,skipcoef=skip_branch(cx,cy,x,y,B)
    loss['archive_alone']=np.square(y-mt).mean(1)
    best_zero='skip' if skip_cal<cost[:,static].mean() else 'fixed'
    loss['zero']=loss[best_zero]
    loss['clairvoyant']=costs.min(1)
    # A hindsight fixed challenger is an unattainable *comparison*, not a fitted policy.
    loss['posthoc_fixed']=costs[:,costs.mean(0).argmin()]
    # Level-only ablation on the selected pairs. No cross-channel correction.
    uncorr=actual_loss(y-mt,correction(np.eye(m),sets))
    loss['plain_fixed']=select(uncorr,idx['fixed'])
    loss['plain_book']=select(uncorr,idx['book1'])
    out=ROOT/stage
    out.mkdir(exist_ok=True)
    label=f'{src}_cost{archive_cost}'
    header=['position','day']+list(loss)
    days=(t2-cal_end)//(24*step)
    with (out/(label+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(zip(t2,days,*loss.values()))
    np.savez_compressed(out/(label+'.npz'),t0=t0,t1=t1,t2=t2,x=x,y=y,mt=mt,
                        sets=sets,cov=cov,test_score=test_score,train_score=train_score,
                        cal_cost=cost,skipcoef=skipcoef,random_idx=random_idx,**idx)
    meta=dict(src=src,stage=stage,archive_cost=archive_cost,shape=[N,m],B=B,k=k,step=step,
              names=names,origin=start.isoformat(),mu=mu.tolist(),sd=sd.tolist(),
              split=[0,left,cal_end,right],pairs=[len(tx),len(cx),len(x)],
              available=[n0,n1,n2],block_days=block,books=books,draws=draws,skip=skipids,
              forecast='ExtraTrees 128 leaf12 on training changes',
              gate='ExtraTrees 128 leaf24 on calibration losses',
              chosen_zero=best_zero,skip_cal=skip_cal,fixed_cal=float(cost[:,static].mean()),
              mean={j:float(v.mean()) for j,v in loss.items()},
              book_optimum=float(train_score[:,books['book1']].min(1).mean()),
              choices={j:len(np.unique(v)) for j,v in idx.items()})
    (out/(label+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    print(stage,label,meta['pairs'],{j:round(meta['mean'][j],7) for j in
        ('skip','fixed','book1','greedy','cluster','full','posthoc_fixed')},flush=True)
    return meta


if __name__=='__main__':
    with threadpool_limits(limits=1):
        for key in ('501','374'):
            for c in (1,2):
                evaluate(key,'dev',c)
