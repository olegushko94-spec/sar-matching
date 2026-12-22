"""Additional calibration only on the official validation split. Existing outcomes are reused for comparison."""
from pathlib import Path
import sys, csv, hashlib, urllib.request
import numpy as np
from air import D,save,zncc as zncc64
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def pyramid(a,b,zncc,check=False):
    def dec(z,n):
        h,w=z.shape
        return z.reshape(h//n,n,w//n,n).mean((1,3))
    pos=None
    for factor in (4,2,1):
        r,q=dec(a,factor),dec(b,factor)
        if pos is None:lo=np.zeros(2,dtype=int);hi=np.array(r.shape)-q.shape[0]
        else:lo=np.maximum(0,pos*2-2);hi=np.minimum(np.array(r.shape)-q.shape[0],pos*2+2)
        if factor==4:
            v=zncc(r,q)
        else:
            w=np.lib.stride_tricks.sliding_window_view(r,q.shape)[lo[0]:hi[0]+1,lo[1]:hi[1]+1]
            w=w-w.mean((-2,-1),keepdims=True)
            q=q-q.mean()
            v=(w*q).sum((-1,-2))/np.sqrt((w*w).sum((-1,-2))*(q*q).sum())
        if check:
            ref=zncc(r,q)[lo[0]:hi[0]+1,lo[1]:hi[1]+1]
            assert np.max(abs(v-ref))<1.e-8
        assert np.all(np.array(v.shape)==hi-lo+1)
        pos=lo+np.unravel_index(v.argmax(),v.shape)
    return pos-32
def main(supp,folder):
    sys.path.insert(0,str(supp.resolve()))
    from experiment import load_tile,zncc,DATA
    from extend import tags
    folder.mkdir(exist_ok=True)
    used=read(supp/'tiles.csv')
    rng=np.random.default_rng(2029)
    raw=[];meta=[]
    with (D/'flood_valid_data.csv').open() as f:valid=[r[0] for r in csv.reader(f)]
    assert len(set(valid))==len(valid)==89 and not set(valid).intersection(t['tile'] for t in used)
    old=read(D/'valid_tiles.csv') if (D/'valid_tiles.csv').exists() else None
    for index,name in enumerate(valid):
        path=folder/name
        assert name==Path(name).name and name.endswith('_S1Hand.tif')
        if not path.exists():
            with urllib.request.urlopen(DATA+name,timeout=90) as response:
                path.write_bytes(response.read())
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if old:assert [old[index]['tile'],old[index]['sha256']]==[name,digest]
        t=tags(path);west,north=t[33922][3:5]; span=512*t[33550][0]
        overlap=any(abs(float(a['west'])-west)<span-1e-9 and abs(float(a['north'])-north)<span-1e-9 for a in used)
        a=load_tile(path)
        bad=int((~np.isfinite(a)).sum())
        meta.append([name,digest,west,north,bad,int(overlap),int(not overlap and not bad)])
        if overlap or bad:continue
        for by in range(0,512,128):
            for bx in range(0,512,128):
                vv,vh=a[:,by:by+128,bx:bx+128]
                dy,dx=rng.integers(-32,33,2)
                q=vh[32+dy:96+dy,32+dx:96+dx]
                surf=zncc64(vv,q)
                y,x=np.unravel_index(surf.argmax(),surf.shape)
                yy,xx=np.ogrid[:65,:65];sq=(y-yy)**2+(x-xx)**2
                err=np.hypot(y-32-dy,x-32-dx)
                raw.append([name,by,bx,dy,dx,y-32,x-32,err,int(err<=2),*[surf[y,x]-surf[sq>r*r].max() for r in (2,5,10)]])
    save('valid_tiles.csv','tile sha256 west north missing overlap included',meta)
    save('valid_queries.csv','tile by bx dy dx est_y est_x error_px correct gap2 gap5 gap10',raw)
    print('included',sum(a[-1] for a in meta),'invalid',sum(a[-3]>0 for a in meta),'overlap',sum(a[-2] for a in meta),'queries',len(raw))
    # The two older splits were already examined in earlier analyses. This is retrospective.
    comp=[];cached=None
    for m in read(supp/'results64.csv'):
        if (m['channel'],m['method'])!=('VH','ZNCC'):continue
        if m['tile']!=cached:
            cached=m['tile']
            a=load_tile(Path(sys.argv[3 if m['split']=='test' else 4])/cached)
        by,bx,dy,dx=[int(m[s]) for s in ('by','bx','dy','dx')]
        vv,vh=a[:,by:by+128,bx:bx+128];q=vh[32+dy:96+dy,32+dx:96+dx]
        iy,ix=pyramid(vv,q,zncc,check=(by==0 and bx==0))
        err=np.hypot(iy-dy,ix-dx)
        comp.append([m[k] for k in 'split tile by bx dy dx correct error_px'.split()]+[iy,ix,err,int(err<=2)])
    save('pyramid.csv','split tile by bx dy dx full full_error_px coarse_y coarse_x pyramid_error_px pyramid',comp)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
