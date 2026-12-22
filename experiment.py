import numpy as np
from PIL import TiffImagePlugin
from pathlib import Path
import zlib

def load_tile(path):
    """Read both separately compressed float32 bands of the v1.1 S1Hand COG."""
    with open(path, 'rb') as f:
        header = f.read(8)
        tags = TiffImagePlugin.ImageFileDirectory_v2(header)
        f.seek(tags.next)
        tags.load(f)
        assert header[:2]==b'II' and tuple(tags[k] for k in (256,257,322,323,259,284,317)) == (512,512,512,512,8,2,1)
        assert 'sample="0" role="description">VV' in tags[42112] and 'sample="1" role="description">VH' in tags[42112]
        bands = []
        for offset, size in zip(tags[324], tags[325]):
            f.seek(offset)
            bands.append(np.frombuffer(zlib.decompress(f.read(size)), dtype='<f4').reshape(512,512))
    return np.array(bands, dtype=np.float64)

import csv
import hashlib
import urllib.request
import sys
import platform

DATA = 'https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand/'
ROOT = Path(__file__).resolve().parent
SIZES = (32,64)
SEED = 2026

def sums(a, k):
    s = np.pad(a.cumsum(0).cumsum(1), ((1,0),(1,0)))
    return s[k:,k:] + s[:-k,:-k] - s[:-k,k:] - s[k:,:-k]

def smooth(a, k):
    return a if k == 1 else sums(np.pad(a,k//2,mode='reflect'),k)/(k*k)

def zncc(ref, q):
    # For fully overlapping windows, no circular wraparound enters the result.
    n = q.shape[0]
    q = q-q.mean()
    q /= np.linalg.norm(q)
    num = np.fft.irfft2(np.fft.rfft2(ref)*np.fft.rfft2(q,s=ref.shape,axes=(0,1)).conj())
    var = sums(ref*ref,n)-sums(ref,n)**2/(n*n)
    assert var.min()>0
    return num[:var.shape[0],:var.shape[1]] / np.sqrt(var)

def estimate(vv, query):
    h = query.shape[0]//2
    corr = [zncc(smooth(vv,k),smooth(query,k))[32-h:97-h,32-h:97-h] for k in (1,3,7)]
    for name,c in zip(['raw','mean3','multi'],[corr[0],corr[1],sum(corr)/3]):
        assert c.shape==(65,65)
        i,j = np.unravel_index(c.argmax(),c.shape)
        y,x = np.ogrid[:65,:65]
        gap = c[i,j] - c[(y-i)**2+(x-j)**2>5**2].max()
        yield name, int(i)-32, int(j)-32, float(c[i,j]), float(gap)

def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(SEED)
    with (ROOT/'flood_test_data.csv').open() as f:
        files = [r[0] for r in csv.reader(f)]
    assert len(files)==len(set(files))==90
    expected = ROOT/'sha256.txt'
    hashes = {} if not expected.exists() else {s.split()[1]:s.split()[0] for s in expected.read_text().splitlines()}
    manifest = []
    rows = []
    tiles = []
    print(platform.python_version(),np.__version__)
    for name in files:
        assert name==Path(name).name and name.endswith('_S1Hand.tif')
        path = folder / name
        if not path.exists():
            with urllib.request.urlopen(DATA+name,timeout=60) as source:
                data=source.read()
            if hashes and hashlib.sha256(data).hexdigest()!=hashes[name]:
                raise ValueError('File mismatch: '+name)
            path.write_bytes(data)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes and hashes[name]!=digest:
            raise ValueError('File mismatch: '+name)
        manifest.append(digest+'  '+name)
        a = load_tile(path)
        if not np.isfinite(a).all():
            print('Excluded (missing values)',name)
            continue
        tiles.append(name)
        for by in range(0,512,128):
            for bx in range(0,512,128):
                vv,vh=a[:,by:by+128,bx:bx+128]
                dy,dx=rng.integers(-32,33,size=2)
                for n in SIZES:
                    y,x = 64+dy-n//2,64+dx-n//2
                    q = vh[y:y+n,x:x+n]
                    for method,iy,ix,score,gap in estimate(vv,q):
                        err=float(np.hypot(iy-dy,ix-dx))
                        rows.append([name,by,bx,dy,dx,n,method,iy,ix,score,gap,err,int(err<=2),int(gap>=.05)])
    if not hashes:
        expected.write_text('\n'.join(manifest)+'\n')
    print('Tiles:',len(tiles))
    with (ROOT/'matches.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('tile block_y block_x true_dy true_dx side method est_dy est_dx peak gap error_px within_2px accepted'.split())
        w.writerows(rows)
    summary=[]
    boot=np.random.default_rng(2027).integers(0,len(tiles),size=(10000,len(tiles)))
    by_size={}
    for n in SIZES:
        acc={}
        for m in ['raw','mean3','multi','raw_gate','mean3_gate','multi_gate']:
            errs = np.array([r[-3] for r in rows if r[5]==n and r[6]==m.split('_')[0] and (not m.endswith('_gate') or r[-1])])
            if not m.endswith('_gate'):
                acc[m]=(errs<=2).reshape(len(tiles),16)
            count=len(errs)
            out=[n,m,count,int((errs<=2).sum()),100*(errs<=2).mean(),np.median(errs),np.percentile(errs,95),np.sqrt(np.mean(errs**2)),int((errs>10).sum())]
            print(*out)
            summary.append(out)
        by_size[n]=acc
        for base in ['raw','mean3']:
            delta=100*(acc['multi'].mean(axis=1)-acc[base].mean(axis=1))
            print(n,'multi minus',base,delta.mean(),'CI',np.percentile(delta[boot].mean(axis=1),[2.5,97.5]))
            print('gain/loss',np.sum(acc['multi']&~acc[base]),np.sum(~acc['multi']&acc[base]))
    intervals=[]
    for m in ['raw','mean3','multi']:
        large,small = by_size[64][m],by_size[32][m]
        delta=100*(large.mean(axis=1)-small.mean(axis=1))
        lo,hi=np.percentile(delta[boot].mean(axis=1),[2.5,97.5])
        intervals.append([m,delta.mean(),lo,hi,int((large & ~small).sum()),int((small & ~large).sum())])
        print('64 vs 32',intervals[-1])
    with (ROOT/'paired.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('method difference_pp ci_low_pp ci_high_pp newly_correct newly_wrong'.split())
        w.writerows(intervals)
    with (ROOT/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('side method evaluated correct accuracy_pct median_px p95_px rmse_px above_10px'.split())
        w.writerows(summary)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'chips')
