"""Public source archives, no extraction or outcome summaries."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, zipfile
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parent
SOURCES={'501':('beijing+multi+site+air+quality+data','10.24432/C5RK5G','Chen, S. (2017). Beijing Multi-Site Air Quality'),
         '374':('appliances+energy+prediction','10.24432/C5VC8G','Candanedo, L. (2017). Appliances Energy Prediction')}


def fetch(n):
    slug,doi,title=SOURCES[n]
    url=f'https://archive.ics.uci.edu/static/public/{n}/{slug}.zip'
    path=ROOT/'raw'/f'uci{n}.zip'
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with urlopen(url,timeout=150) as r:
            payload=r.read()
        stage=path.with_suffix('.pending')
        stage.write_bytes(payload)
        with zipfile.ZipFile(stage) as z:
            assert z.testzip() is None
        stage.replace(path)
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    print(n,path.stat().st_size,sha,flush=True)
    return dict(id=n,title=title,url=url,doi=doi,license='CC BY 4.0',sha256=sha,bytes=path.stat().st_size)


if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        data=list(pool.map(fetch,SOURCES))
    dest=ROOT/'sources.json'
    if dest.exists() and json.loads(dest.read_text())!=data:
        raise RuntimeError('Archive fingerprint changed')
    dest.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
