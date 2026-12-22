"""Extended, CPU-only replication for the 64 x 64 patch experiments."""
from experiment import ROOT, load_tile, zncc, DATA
from PIL import TiffImagePlugin
import csv, sys, hashlib, json, zlib, urllib.request
import numpy as np
from pathlib import Path

def save(name,head,rows):
    with (ROOT/name).open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(head.split())
        writer.writerows(rows)

def tags(path):
    with path.open('rb') as f:
        header=f.read(8)
        t=TiffImagePlugin.ImageFileDirectory_v2(header)
        f.seek(t.next)
        t.load(f)
    assert header[:2]==b'II' and [t[k] for k in (256,257,322,323,259,317)]==[512,512,512,512,8,1]
    assert 4326 in t[34735] and np.allclose(t[33550][:2],8.983152841195215e-5,rtol=0,atol=1e-14)
    return t

def band(path,index,s1):
    t=tags(path)
    assert np.allclose(s1[33922],t[33922],rtol=0,atol=1e-9)
    assert t[258][index]==16 and t[339][index] in (1,2)
    if index==7: assert 'sample="7" role="description">B8' in t[42112] and t[284]==2
    with path.open('rb') as f:
        f.seek(t[324][index])
        return np.frombuffer(zlib.decompress(f.read(t[325][index])),dtype='<i2' if t[339][index]==2 else '<u2').reshape(512,512)

def warp(a,theta=5.,scale=.9):
    # Inverse resampling in (column, row) coordinates. All samples are in bounds.
    y,x=np.indices(a.shape)-31.5
    c,s=np.cos(np.deg2rad(theta)),np.sin(np.deg2rad(theta))
    u=31.5+scale*(x*c-y*s)
    v=31.5+scale*(x*s+y*c)
    i,j=np.floor(v).astype(int),np.floor(u).astype(int)
    assert min(i.min(),j.min())>=0 and max(i.max(),j.max())<63
    b,d=u-j,v-i
    return (1-d)*((1-b)*a[i,j]+b*a[i,j+1])+d*((1-b)*a[i+1,j]+b*a[i+1,j+1])

def bins(z):
    return np.searchsorted(np.quantile(z,np.arange(1,8)/8),z,side='right')

def mi(ref,q):
    # Cross-correlate 8 binary indicator images. Count only full overlaps.
    def spectra(a):
        return np.fft.rfft2((np.arange(8)[:,None,None]==bins(a)).astype(float),s=(128,128),axes=(-2,-1))
    a,b=spectra(ref),spectra(q)
    counts=np.rint(np.fft.irfft2(a[:,None]*b[None,:].conj(),axes=(-2,-1))[:,:,:65,:65])
    assert counts.min()>=0 and np.all(counts.sum((0,1))==4096)
    n=np.arange(4097)
    f=n*np.log(np.maximum(n,1))
    def term(c): return f[c.astype(np.int32)]
    return (term(counts).sum((0,1))-term(counts.sum(0)).sum(0)-term(counts.sum(1)).sum(0)+f[-1])/4096

def check_mi(ref,q,c):
    aa,bb=bins(ref),bins(q)
    for i,j in [(0,0),(31,29),(64,64),np.unravel_index(c.argmax(),c.shape)]:
        p=np.bincount((aa[i:i+64,j:j+64]*8+bb).ravel(),minlength=64).reshape(8,8)/4096
        den=p.sum(1)[:,None]*p.sum(0)[None,:]
        mask=p>0
        assert abs((p[mask]*np.log(p[mask]/den[mask])).sum()-c[i,j])<1.e-11

def distance(t,yy,dx,dy):
    # Local linearization on WGS84 at the mid-latitude of the pair of centres.
    phi=np.deg2rad(t[33922][4]-(yy+dy/2)*t[33550][1])
    inv_f,a=t[34736]; f=1/inv_f; e2=f*(2-f)
    w=np.sqrt(1-e2*np.sin(phi)**2)
    mx=np.deg2rad(t[33550][0])*a*np.cos(phi)/w
    my=np.deg2rad(t[33550][1])*a*(1-e2)/w**3
    return np.hypot(dx*mx,dy*my),mx,my

def main(chips,extra):
    extra.mkdir(parents=True,exist_ok=True)
    dest=ROOT/'extra_sha256.txt'
    known={s.split()[1]:s.split()[0] for s in dest.read_text().splitlines()} if dest.exists() else {}
    hashes=[]
    def fetch(name):
        assert Path(name).name==name and name.endswith('.tif')
        path=extra/name
        if not path.exists():
            with urllib.request.urlopen(DATA.replace('S1Hand',name.split('_')[-1][:-4])+name,timeout=120) as r:
                data=r.read()
            if known: assert hashlib.sha256(data).hexdigest()==known[name]
            path.write_bytes(data)
        hh=hashlib.sha256(path.read_bytes()).hexdigest()
        if known: assert hh==known[name]
        hashes.append(hh+'  '+name)
        return path
    orig={(r['tile'],int(r['block_y']),int(r['block_x'])):r for r in csv.DictReader((ROOT/'matches.csv').open()) if r['method']=='raw' and r['side']=='64'}
    rng=np.random.default_rng(2028)
    events={e['properties']['location']:e['properties'] for e in json.load((ROOT/'event_dates.json').open())['features']}
    events['Mekong']=events['Cambodia']
    manifest=[]; allrows=[]
    for dataset in ('test','bolivia'):
        for name,lab in csv.reader((ROOT/('flood_'+dataset+'_data.csv')).open()):
            evt=name.split('_')[0]
            s1=chips/name if dataset=='test' else fetch(name)
            t=tags(s1); a=load_tile(s1)
            valid=np.isfinite(a).all()
            s2name=name.replace('_S1Hand','_S2Hand')
            ev=events[evt]
            manifest.append([dataset,name,evt,t[33922][3],t[33922][4],t[33550][0],ev['s1_date'],ev['s2_date'] if dataset=='test' and valid else '',s2name if dataset=='test' and valid else '',lab if dataset=='test' and valid else '',int(valid),int((~np.isfinite(a)).sum())])
            if not valid: continue
            if dataset=='test':
                s2=band(fetch(s2name),7,t)
                labels=band(fetch(lab),0,t)
                assert set(np.unique(labels))<={-1,0,1}
            for by in range(0,512,128):
                for bx in range(0,512,128):
                    if dataset=='test':
                        old=orig[name,by,bx]
                        dy,dx=int(old['true_dy']),int(old['true_dx'])
                    else: dy,dx=map(int,rng.integers(-32,33,2))
                    ref=a[0,by:by+128,bx:bx+128]
                    y,x=by+32+dy,bx+32+dx
                    q=a[1,y:y+64,x:x+64]
                    scenes=[('VH',q)]
                    cat='NA'; water=valid_n=-1
                    if dataset=='test':
                        l=labels[y:y+64,x:x+64]
                        valid_n=(l>=0).sum(); water=(l==1).sum()
                        cat='unknown' if valid_n<.9*4096 else 'dry' if water<=.1*valid_n else 'water' if water>=.9*valid_n else 'mixed'
                        scenes.append(('warp',warp(q)))
                        b=s2[y:y+64,x:x+64].astype(float)
                        if b.min()>0 and b.std()>0: scenes.append(('B8',b))
                    for channel,query in scenes:
                        for method in (('ZNCC','MI') if dataset=='test' else ('ZNCC',)):
                            corr=zncc(ref,query) if method=='ZNCC' else mi(ref,query)
                            if method=='MI' and by==bx==0: check_mi(ref,query,corr)
                            assert corr.shape==(65,65) and np.isfinite(corr).all()
                            i,j=np.unravel_index(corr.argmax(),corr.shape)
                            ry,rx=np.ogrid[:65,:65]
                            dist=(ry-i)**2+(rx-j)**2
                            gaps=[corr[i,j]-corr[dist>r*r].max() for r in (2,5,10)]
                            ey,ex=int(i)-32-dy,int(j)-32-dx
                            if dataset=='test' and channel=='VH' and method=='ZNCC':
                                assert abs(gaps[1]-float(old['gap']))<1e-9 and (ey+dy,ex+dx)==(int(old['est_dy']),int(old['est_dx']))
                            err=np.hypot(ex,ey)
                            meters,mx,my=distance(t,y+32,ex,ey)
                            allrows.append([dataset,name,evt,by,bx,dy,dx,channel,method,ey,ex,err,meters,mx,my,int(err<=2),corr[i,j],*gaps,cat,valid_n,water])
            print(name,len(allrows),flush=True)
    save('tiles.csv','split tile event west north deg_step date_s1 date_s2 optical mask included missing_s1_samples',manifest)
    save('results64.csv','split tile event by bx dy dx channel method error_y error_x error_px map_m mx my correct score gap2 gap5 gap10 surface valid_count water_count',allrows)
    if not known: dest.write_text('\n'.join(hashes)+'\n')

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'chips',Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'extra')
