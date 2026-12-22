"""Run the image-matching experiments from this repository with Python 3.12."""
from pathlib import Path
import argparse, csv, json, math, subprocess, sys
ROOT=Path(__file__).resolve().parent
def run(script,*args):
    subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,check=True)
def compare(*tables):
    for name in tables:
        def rows(prefix):
            with (ROOT/(prefix+name+'.csv')).open(encoding='utf8') as f:
                return list(csv.reader(f))
        got,expected=rows(''),rows('expected_')
        if len(got)!=len(expected):
            raise ValueError(f'Row count mismatch in {name}')
        for i,(a,b) in enumerate(zip(got,expected),1):
            if len(a)!=len(b): raise ValueError(f'Column count mismatch in {name} row {i}')
            for x,y in zip(a,b):
                if x==y:continue
                try:
                    if math.isclose(float(x),float(y),abs_tol=1e-7,rel_tol=1e-7):continue
                except ValueError:pass
                raise ValueError(f'{name} row {i}: {x} vs {y}')
        print('Verified',name,flush=True)

def setup_flights():
    settings=json.loads((ROOT/'scenes.json').read_text())
    for name in ['scene_3','scene_3_prior','scene_4']:
        p=ROOT/name
        p.mkdir(exist_ok=True)
        (p/'config.json').write_text(json.dumps(settings[name],indent=2))

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='action',required=True)
    sub.add_parser('satellite',help='Experiments 1–4, including calibration and WorldCover')
    sub.add_parser('multifly',help='Experiment 5, requires the flight dependencies and curl')
    sub.add_parser('prepare-flights',help='Create local flight configurations without downloading data')
    air=sub.add_parser('air',help='Experiment 6, requires a local SARMV3D-Imaging-2.0 folder')
    air.add_argument('dataset',type=Path)
    sub.add_parser('verify',help='Check results after all three runs')
    args=cli.parse_args()
    if not __debug__:raise RuntimeError('Run with assertions enabled.')
    if args.action=='satellite':
        run('experiment.py');run('extend.py');run('analyse.py')
        run('calibrate.py',ROOT,ROOT/'calibration',ROOT/'chips',ROOT/'extra')
        run('cover.py',ROOT)
        compare('methods','summary','covariance','leave_event_out')
    elif args.action in ['prepare-flights','multifly']:
        setup_flights()
        if args.action=='multifly':
            run('run.py');run('check_results.py')
    elif args.action=='air':
        folder=args.dataset.resolve()
        run('height.py',folder);run('air.py',folder/'SARData')
    elif args.action=='verify':
        run('check.py',ROOT);run('check_results.py')
        compare('air_totals','pyramid_totals','cover_totals','transfer','grid','methods','summary','covariance','leave_event_out')
if __name__=='__main__':main()
