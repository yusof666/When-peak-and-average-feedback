"""After-the-fact decomposition. No estimator or schedule is refitted."""
from telemetry import ROOT,correction,actual_loss,SRC
import json,csv
import numpy as np


def main():
    rows=[]
    for src in SRC:
        path=ROOT/'test'/(src+'_cost1')
        meta=json.loads(path.with_suffix('.json').read_text())
        data=np.load(path.with_suffix('.npz'))
        risk=actual_loss(data['y']-data['mt'],correction(data['cov'],data['sets']))
        j=meta['books']['book1']
        f=meta['books']['fixed'][0]
        test=risk.mean(0)
        cal=data['cal_cost'].mean(0)
        actual=meta['mean']['book1']
        oracle=risk[:,j].min(1).mean()
        row=dict(src=src,fix=f,left=j[0],right=j[1],contains_fixed=f in j,
                 cal_fixed=cal[f],cal_a=cal[j[0]],cal_b=cal[j[1]],
                 test_fixed=test[f],test_a=test[j[0]],test_b=test[j[1]],
                 left_share=float((data['book1']==j[0]).mean()),actual=actual,
                 oracle_pair=oracle,menu_penalty=test[j].min()-test[f],
                 routing_change=actual-test[j].min(),routing_regret=actual-oracle)
        assert abs(actual-test[f]-row['menu_penalty']-row['routing_change'])<1e-12
        rows.append(row)
    with (ROOT/'results'/'diagnosis.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__': main()
