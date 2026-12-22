"""All percentages are computed from observation counts before rounding."""
from extend import ROOT,save
import numpy as np
import csv
from datetime import datetime
from collections import Counter
D=np.genfromtxt(ROOT/'results64.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
def summary(a,mask=None):
    b=a if mask is None else a[mask]
    n,k=len(a),len(b)
    if not k:return [n,0,0,0]+['']*5
    y=b['error_px']
    return [n,k,b['correct'].sum(),100*k/n,100*b['correct'].mean(),np.sqrt((y*y).mean()),np.percentile(y,95),np.percentile(b['map_m'],95),int((y>10).sum())]
cols='total evaluated correct accepted_pct correct_pct rmse_px p95_px p95_map_m above_10'
def info(s,a,mask=None):
    vals=summary(a,mask)
    print(s,' '.join(f'{v:.3f}' if isinstance(v,float) else str(v) for v in vals))
    return vals
def region(a):
    return a[(a['channel']=='VH')&(a['method']=='ZNCC')]
raw=region(D[D['split']=='test'])
hold=region(D[D['split']=='bolivia'])
assert len(raw)==1344 and len(hold)==112 and len(D)==8176
print('Grid lengths',raw['mx'].min(),raw['mx'].max(),raw['my'].min(),raw['my'].max())
boot=np.random.default_rng(2027).integers(0,84,(10000,84))
def diff(a,b):
    assert all(np.array_equal(a[k],b[k]) for k in ['tile','by','bx','dy','dx'])
    y=100*(a['correct']-b['correct']).reshape(84,16).mean(1)
    return [y.mean(),*np.percentile(y[boot].mean(1),[2.5,97.5])]
s=[]; changes=[]
for c in ('VH','warp','B8'):
    a=D[(D['split']=='test')&(D['channel']==c)]
    z=a[a['method']=='ZNCC']; m=a[a['method']=='MI']
    for alg,b in [('ZNCC',z),('MI',m),('ZNCC_gate',z)]:
        s.append([c,alg,*info(c+' '+alg,b,b['gap5']>=.05 if alg.endswith('gate') else None)])
    changes.append([c,'MI-ZNCC',*diff(m,z)])
    if c!='VH':changes.append([c,'ZNCC-VHbase',*diff(z,raw)])
print(changes)
save('methods.csv','channel method '+cols,s)
save('differences.csv','channel comparison diff_pp low95 high95',changes)
for key in ['event','surface']:
    values=[]
    for level in sorted(set(raw[key])):
        a=raw[raw[key]==level]
        values.append([level,*info(level,a),*info(level+' gate',a,a['gap5']>=.05)])
    save(key+'.csv',key+' '+cols+' '+' '.join('gate_'+v for v in cols.split()),values)
def fit(a):
    # Smallest threshold attaining at least 95% within the development sample.
    for t in range(21):
        good=a['gap5']>=t/100
        if good.any() and a['correct'][good].mean()>=.95:return t/100
    raise ValueError('no qualifying threshold')
t=fit(raw)
print('calibration',t)
cv=[]; selected=[]
for event in sorted(set(raw['event'])):
    learn=raw[raw['event']!=event]
    b=raw[raw['event']==event]
    tt=fit(learn)
    mask=b['gap5']>=tt
    cv.append([event,tt,*info(event+' CV '+str(tt),b,mask)])
    selected.extend(b[mask])
info('pooled CV',np.array(selected,dtype=raw.dtype))
save('leave_event_out.csv','held_out threshold '+cols,cv)
curve=[]
for group,a in [('test',raw),('bolivia',hold)]:
    for r in (2,5,10):
        for ti in range(21):
            mask=a['gap'+str(r)]>=ti/100
            curve.append([group,r,ti/100,*summary(a,mask)])
            if (ti==5 or r==5 and ti in [0,1,2,3,4,6,7,8,10,15,20]): info(f'{group} r{r} {ti/100}',a,mask)
save('curve.csv','split radius threshold '+cols,curve)
# Correction for systematic bias and a regularized conditional pixel covariance.
res=[]
for low,high in [(0,.02),(.02,.05),(.05,.10),(.10,2.01)]:
    def errors(a):
        b=a[(a['gap5']>=low)&(a['gap5']<high)]
        return np.stack([b['error_x'],b['error_y']],axis=1)
    e=errors(raw); h=errors(hold)
    bias=e.mean(axis=0); cov=np.cov(e.T)+np.eye(2)/12
    assert np.linalg.eigvalsh(cov).min()>0
    def rms(b):return np.sqrt((b*b).sum(axis=1).mean()) if len(b) else ''
    dist=((h-bias)@np.linalg.inv(cov)*(h-bias)).sum(1)
    res.append([low,high,len(e),*bias,cov[0,0],cov[0,1],cov[1,1],rms(e),len(h),rms(h),int((dist<=5.991).sum())])
    print('cov',*[round(float(x),4) if x!='' else 'NA' for x in res[-1]])
save('covariance.csv','min_gap max_gap n bias_x bias_y var_x cov_xy var_y rmse hold_n hold_rmse inside_ellipse',res)
def date(s):return datetime.strptime(s,'%Y/%m/%d')
delta={r['tile']:abs((date(r['date_s1'])-date(r['date_s2'])).days) for r in csv.DictReader((ROOT/'tiles.csv').open()) if r['date_s2']}
print(Counter(delta.values()))
dt=[]
for sep in sorted(set(delta.values())):
    for c in ('VH','B8'):
        for method in ('ZNCC','MI'):
            a=D[(D['split']=='test')&(D['channel']==c)&(D['method']==method)]
            b=a[[delta[t]==sep for t in a['tile']]]
            dt.append([sep,c,method,*info(f'{sep} {c} {method}',b)])
save('by_day.csv','days channel method '+cols,dt)
