"""Create or verify the dated lock. Refuse to overwrite completed evaluations."""
from pathlib import Path
from hashlib import sha256
import sys,json,datetime,platform
import telemetry,analysis
from threadpoolctl import threadpool_limits
BD=Path(__file__).resolve().parent
CHECK=['plan.md','external.md','decision.md','requirements.txt','sources.json','extra_sources.json',
       'fetch.py','fetch_extra.py','analysis.py','telemetry.py','confirm.py']
def digest(p):return sha256(p.read_bytes()).hexdigest()
def snapshot():
    return {name:digest(BD/name) for name in CHECK}


def main():
    lock=BD/'freeze.json'
    if sys.argv[1:] == ['--lock']:
        assert not (BD/'test').exists()
        with lock.open('x') as f:
            json.dump(dict(time=datetime.datetime.now().astimezone().isoformat(),python=platform.python_version(),
                           files=snapshot()),f,indent=2)
        print('lock',digest(lock))
        return
    assert sys.argv[1:]==['--run']
    assert json.loads(lock.read_text())['files']==snapshot()
    out=BD/'test'
    out.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        for src in telemetry.SRC:
            for c in ([1] if src=='235' else [1,2]):
                label=f'{src}_cost{c}'
                saved=out/(label+'.done')
                if saved.exists():
                    assert all(digest(out/k)==v for k,v in json.loads(saved.read_text()).items())
                    continue
                assert not any(out.glob(label+'.*')), 'inspect partial outputs before resuming'
                telemetry.evaluate(src,'test',c)
                files={p.name:digest(p) for p in sorted(out.glob(label+'.*'))}
                assert len(files)==3
                saved.write_text(json.dumps(files,indent=2))
        analysis.run(out)
    print('end',digest(lock),digest(out/'comparisons.csv'))


if __name__=='__main__':
    main()
