from concurrent.futures import ThreadPoolExecutor
from fetch import SOURCES,fetch,ROOT
import json
EXTRA={'360':('air+quality','10.24432/C59K5F','Vito, S. (2008). Air Quality'),
       '235':('individual+household+electric+power+consumption','10.24432/C58K54',
              'Hebrail, G. & Berard, A. (2006). Individual Household Electric Power Consumption')}
if __name__=='__main__':
    SOURCES.update(EXTRA)
    with ThreadPoolExecutor(max_workers=2) as pool:
        data=list(pool.map(fetch,EXTRA))
    dest=ROOT/'extra_sources.json'
    if dest.exists() and json.loads(dest.read_text())!=data:
        raise RuntimeError('Archive fingerprint changed')
    dest.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
