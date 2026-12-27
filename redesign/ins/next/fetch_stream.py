from concurrent.futures import ThreadPoolExecutor
from fetch import SOURCES,fetch,ROOT
import json
EXTRA={'394':('pm2+5+data+of+five+chinese+cities','10.24432/C52K58',
              'Chen, S. (2016). PM2.5 Data of Five Chinese Cities'),
       '274':('sml2010','10.24432/C5RS3S','Romeu-Guallart, P. & Zamora-Martinez, F. (2014). SML2010')}
if __name__=='__main__':
    SOURCES.update(EXTRA)
    with ThreadPoolExecutor(max_workers=2) as pool:
        data=list(pool.map(fetch,EXTRA))
    dest=ROOT/'stream_sources.json'
    if dest.exists() and json.loads(dest.read_text())!=data:
        raise RuntimeError('Archive fingerprint changed')
    dest.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
