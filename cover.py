"""Use ESA WorldCover 2020 v100 only as a later land-cover stratification. No fitting."""
from pathlib import Path
import csv, sys, hashlib, zlib, io, urllib.request, collections
from PIL import TiffImagePlugin as T
import numpy as np
D=Path(__file__).resolve().parent
dest=D/'world_cache'
base='https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/'
def fname(lon,lat):
    return 'ESA_WorldCover_10m_2020_v100_'+('S' if lat<0 else 'N')+f'{abs(lat):02d}'+('W' if lon<0 else 'E')+f'{abs(lon):03d}_Map.tif'
def read_csv(f):
    with f.open(encoding='utf-8') as h:return list(csv.DictReader(h))
def save(out,header,rows):
    with (D/out).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)
def points(supp):
    tiles={r['tile']:r for r in read_csv(supp/'tiles.csv')}
    for m in read_csv(supp/'results64.csv'):
        if (m['split'],m['channel'],m['method'])!=('test','VH','ZNCC'): continue
        t=tiles[m['tile']]
        def ind(a,b):return int(m[a])+32+int(m[b])+np.arange(64)+.5
        xs=float(t['west'])+float(t['deg_step'])*ind('bx','dx')
        ys=float(t['north'])-float(t['deg_step'])*ind('by','dy')
        # 3 degree tiles. Pixel centres are sampled by the containing pixel rule.
        ix=np.floor(xs*12000).astype(int)
        iy=np.floor(-ys*12000).astype(int)
        yield m,ix,iy
def steps(supp):
    dest.mkdir(exist_ok=True)
    required=collections.defaultdict(set)
    for m,ix,iy in points(supp):
        for a in set((ix//36000)*36+ix%36000//1024):
            for b in set((iy//36000)*36+iy%36000//1024):
                required[fname(3*int(a//36),-3*int(b//36+1))].add(36*(b%36)+a%36)
    records={}
    def read(k,start,n):
        name=f'{k}_{start}_{n}'
        f=dest/name
        if not f.exists():
            url=urllib.request.Request(base+k,headers={'Range':f'bytes={start}-{start+n-1}'})
            with urllib.request.urlopen(url,timeout=60) as r:
                assert r.status==206
                data=r.read(n+1)
            assert len(data)==n
            f.write_bytes(data)
        data=f.read_bytes();assert len(data)==n
        records[name]=[k,start,n,hashlib.sha256(data).hexdigest()]
        return data
    blocks={}
    for k in sorted(required):
        f=io.BytesIO(read(k,0,65536))
        t=T.ImageFileDirectory_v2(f.read(8));f.seek(t.next);t.load(f)
        assert [t[j] for j in (256,257,322,323,259,317)]==[36000,36000,1024,1024,8,1]
        assert fname(int(t[33922][3]),int(t[33922][4])-3)==k and 4326 in t[34735]
        assert np.allclose(t[33550][:2],[1/12000]*2,rtol=0,atol=1e-13)
        for b in sorted(required[k]):
            z=read(k,t[324][b],t[325][b])
            blocks[k,b]=np.frombuffer(zlib.decompress(z),np.uint8).reshape((1024,1024))
    output=[]
    keys=[0,10,20,30,40,50,60,70,80,90,95,100]
    for m,ix,iy in points(supp):
        a=(ix//36000)*36+ix%36000//1024
        b=(iy//36000)*36+iy%36000//1024
        arr=np.zeros((64,64),np.uint8)
        for x in set(a):
            for y in set(b):
                k=fname(3*int(x//36),-3*int(y//36+1))
                arr[np.ix_(b==y,a==x)]=blocks[k,36*(y%36)+x%36][np.ix_(iy[b==y]%36000%1024,ix[a==x]%36000%1024)]
        assert set(np.unique(arr))<=set(keys)
        c=np.bincount(arr.flatten(),minlength=101)
        groups={'built':c[50],'trees':c[10],'open':c[20]+c[30]+c[40]+c[60]+c[100],'water_wet':c[80]+c[90]+c[95],'snow':c[70]}
        label='unknown' if c[0]>409.6 else next((n for n,v in groups.items() if v>2048),'mixed')
        output.append([m[v] for v in 'tile by bx dy dx event correct gap5'.split()]+[label]+[c[j] for j in keys])
    save('cover.csv','tile by bx dy dx event correct gap5 cover '+' '.join('n'+str(j) for j in keys),output)
    entries=[records[k] for k in sorted(records)]
    destfile=D/'world_blocks.csv'
    if destfile.exists():
        expected=read_csv(destfile)
        assert [list(r.values()) for r in expected]==[list(map(str,r)) for r in entries]
    else:save(destfile.name,'filename start length sha256',entries)
    print(len(records),len(required),len(output))
if __name__=='__main__':steps(Path(sys.argv[1]))
