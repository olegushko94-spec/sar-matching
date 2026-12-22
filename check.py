"""Rebuild all numerical summaries without network or original images."""
from pathlib import Path
import csv,sys,math
import numpy as np
from air import D,save
def data(p):
    with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def key(r):return tuple(r[k] for k in ('tile','by','bx','dy','dx'))
def score(t,r,k):
    kept=[a for a in t if float(a['gap'+str(r)])>=k/100]
    s=sum(int(a['correct']) for a in kept)
    return [len(t),len(kept),s,s/len(kept) if kept else 0]
def main(supp):
    if supp is None:
        rows=data(D/'test_baseline.csv')
    else:
        rows=[a for a in data(supp/'results64.csv') if a['channel']=='VH' and a['method']=='ZNCC']
        keys='split tile by bx dy dx correct gap2 gap5 gap10'.split()
        serialized=[{k:r[k] for k in keys} for r in rows]
        if (D/'test_baseline.csv').exists():assert data(D/'test_baseline.csv')==serialized
        else:save('test_baseline.csv',' '.join(keys),[list(r.values()) for r in serialized])
    base={key(r):r for r in rows}
    val=data(D/'valid_queries.csv')
    items=data(D/'valid_tiles.csv')
    assert len(items)==89 and sum(int(r['included']) for r in items)==80
    assert not set(q['tile'] for q in rows).intersection(q['tile'] for q in items)
    assert not any(int(r['overlap']) for r in items)
    assert len(base)==1456 and len(val)==1280
    for a in val:
        assert (math.hypot(int(a['est_y'])-int(a['dy']),int(a['est_x'])-int(a['dx']))<=2)==bool(int(a['correct']))
    grid=[[r,k,*score(val,r,k)] for r in [2,5,10] for k in range(21)]
    save('grid.csv','radius threshold_hundredths n kept correct fraction',grid)
    best=max([a for a in grid if a[5]>=.95],key=lambda a:(a[3],a[5],-a[0],-a[1]))
    assert best[:5]==[10,4,1280,935,895]
    print('calibration',best)
    cal=[]
    for name in ['test','bolivia']:
        group=[a for a in rows if a['split']==name]
        for r,k in [(2,3),(5,3),(5,5),tuple(best[:2])]:
            cal.append([name,r,k,*score(group,r,k)])
    print('transfer',cal[3],cal[-1])
    save('transfer.csv','split radius threshold_hundredths n kept correct fraction',cal)
    c=data(D/'cover.csv')
    assert len(c)==1344 and len({key(a) for a in c})==1344
    for a in c:
        assert a['correct']==base[key(a)]['correct'] and a['gap5']==base[key(a)]['gap5']
        assert sum(int(a[k]) for k in a if k.startswith('n'))==4096
    summary=[]
    for name in sorted(set(a['cover'] for a in c)):
        g=[a for a in c if a['cover']==name]
        summary.append([name,len(set(a['tile'] for a in g)),len(g),sum(int(a['correct']) for a in g),*score(g,5,5)[1:]])
    save('cover_totals.csv','group tiles n correct kept kept_correct kept_fraction',summary)
    print('cover',summary)
    p=data(D/'pyramid.csv')
    assert len(p)==len(base) and all(base[key(a)]['correct']==a['full'] for a in p)
    pr=[]
    for name in ['test','bolivia']:
        g=[a for a in p if a['split']==name]
        f=np.array([int(a['full']) for a in g]);q=np.array([int(a['pyramid']) for a in g])
        v=100*(q-f).reshape(-1,16).mean(1)
        ci=np.percentile(np.random.default_rng(2027).choice(v,(10000,len(v))).mean(1),[2.5,97.5])
        pr.append([name,len(g),sum(f),sum(q),int((q>f).sum()),int((q<f).sum()),v.mean(),*ci])
    save('pyramid_totals.csv','split n full pyramid gains losses difference_pp low95 high95',pr)
    print('pyramid',pr)
    stats=[]
    for name in ['air','offsets']:
        a=data(D/(name+'.csv'))
        assert len(a)==(4032 if name=='air' else 5376)
        assert len(set(tuple(r[k] for k in 'height ref view channel square shift_e shift_n'.split()) for r in a))==len(a)
        for r in a:
            x,y,bx,by,dx,dy=[int(r[k]) for k in 'east_px north_px back_e back_n shift_e shift_n'.split()]
            assert int(r['within2'])==(math.hypot(x-dx,y-dy)<=2)
            assert int(r['accepted'])==(float(r['gap5'])>=.05)
            assert int(r['reciprocal'])==(int(r['accepted']) and math.hypot(x+bx,y+by)<=2)
        for h in sorted(set(int(r['height']) for r in a)):
            for label in ['same','cross',45,90,135,180]:
                def pick(r):
                    if label=='same':return r['ref']==r['view']
                    if label=='cross':return r['ref']!=r['view']
                    return round(float(r['angle'])/45)*45==label
                g=[r for r in a if int(r['height'])==h and pick(r)]
                ok=np.array([int(r['within2']) for r in g])
                counts=[]
                for v in ['accepted','reciprocal']:
                    yn=np.array([int(r[v]) for r in g])
                    counts.extend([yn.sum(),yn@ok,yn.sum()-yn@ok])
                stats.append([name,h,label,len(g),ok.sum(),*counts,np.median([float(r['displacement_px']) for r in g])])
                if label in ['same','cross']:print(*stats[-1])
    save('air_totals.csv','series height group n within2 accepted accepted_within accepted_outside reciprocal reciprocal_within reciprocal_outside median_px',stats)
    assert [list(r[3:11]) for r in stats if r[1:3]==[11,'cross']]==[[1176,2,106,0,106,5,0,5],[4704,19,382,0,382,13,0,13]]
    assert all(r[3]==r[4]==r[6]==r[9] for r in stats if r[2]=='same')
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
