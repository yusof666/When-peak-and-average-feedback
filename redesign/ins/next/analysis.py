"""Paired circular moving-day blocks. No treating overlapping observations as iid."""
from pathlib import Path
import json, csv, math
import numpy as np

BASE=Path(__file__).resolve().parent
REPS=20000
SEED=310721
COMP=['zero','greedy','clock','fixed','mutual_info','magnitude','random',
      'cluster','cluster_rerank','point_greedy','full','book2','book3','posthoc_fixed']


def bootstrap(loss,days,T,span,rng):
    # Circular blocks of actual calendar days, including days with no complete pair.
    daily=np.zeros((T,loss.shape[1]))
    np.add.at(daily,days,loss)
    counts=np.bincount(days,minlength=T)
    all_stats=np.column_stack((daily,counts))
    result=[]
    n=math.ceil(T/span)
    for start in range(0,REPS,500):
        indices=(rng.integers(0,T,size=(min(REPS-start,500),n,1))+np.arange(span))%T
        draw=indices.reshape(len(indices),-1)[:,:T]
        sums=all_stats[draw].sum(1)
        assert sums[:,-1].min()>0
        result.append(sums[:,:-1]/sums[:,[-1]])
    return np.concatenate(result)


def analyze(path):
    meta=json.loads(path.with_suffix('.json').read_text())
    tab=np.genfromtxt(path,names=True,delimiter=',')
    columns=['book1','clock_book']+COMP
    loss=np.column_stack([tab[c] for c in columns])
    T=math.ceil((meta['split'][3]-meta['split'][2])/(24*meta['step']))
    rows=[]
    for scale in [1,2]:
        span=scale*meta['block_days']
        rng=np.random.default_rng(SEED+span+int(meta['src']))
        simulated=bootstrap(loss,tab['day'].astype(int),T,span,rng)
        for case,ref in [(0,j) for j in range(2,len(columns))]+[(1,4),(1,2)]:
            gain=loss[:,ref]-loss[:,case]
            ds=simulated[:,ref]-simulated[:,case]
            relative=100*ds/simulated[:,ref]
            lo,hi=np.quantile(relative,[.025,.975])
            strict=np.quantile(relative,.05/8)
            sd=ds.std(ddof=1)
            rows.append(dict(src=meta['src'],cost=meta['archive_cost'],method=columns[case],
                         reference=columns[ref],days=T,windows=len(loss),span=span,
                         risk=loss[:,case].mean(),ref_risk=loss[:,ref].mean(),
                         gain=gain.mean(),relative=100*gain.mean()/loss[:,ref].mean(),
                         ci_lo=lo,ci_hi=hi,lower8=strict,block_se=sd,
                         med_delta=np.median(gain),better=float(np.mean(gain>0)),
                         worse=float(np.mean(gain<0)),
                         approx_detectable_percent=100*3.34*sd/loss[:,ref].mean()))
    return rows


def run(folder):
    rows=[]
    for f in sorted(folder.glob('*_cost*.csv')):
        rows+=analyze(f)
    with (folder/'comparisons.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    print('comparisons',len(rows))


if __name__=='__main__':
    run(BASE/'dev')
