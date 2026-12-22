"""Occupancy on the grid of an actual Sentinel-1 RTC product. No position inference."""
import io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from scipy.spatial.transform import Rotation, Slerp
from multifly import opened
from read_s1 import fetch, url, epsg

def matrix(sensor):
    return np.array(json.loads(Path('tf_'+sensor+'.json').read_text())['matrix'])

def project(d):
    table=lambda n: pd.read_csv(io.BytesIO(d[n+'.csv']))
    ins, nodes, ts=map(table,['ins/ins','ins/pose_nodes','radar/timestamps'])
    matched=ins.dropna(subset=['frame_id']).sort_values('frame_id')
    assert np.array_equal(matched.frame_id.values,ts.frame_id.values)
    poses=ins.set_index('timestamp_ns').loc[nodes.timestamp_ns]
    base=poses.index[0]
    times=(poses.index.to_numpy()-base)*1e-9
    assert np.all(np.diff(times)>0)
    orient=Slerp(times,Rotation.from_quat(poses[['qx','qy','qz','qw']].to_numpy()))
    def pose(t):
        return np.column_stack([np.interp(t,times,poses[k]) for k in ['pos_x','pos_y','pos_z']])
    ref=json.loads(d['ins/nav_sat_ref.json'])
    lon,lat=ref['longitude'],ref['latitude']
    x0,y0=Transformer.from_crs(4326,32632,always_xy=True).transform(lon,lat)
    tr=Transformer.from_crs(32632,epsg,always_xy=True)
    if not Path('vv.tif').exists():
        fetch(lon,lat)
    with rasterio.open('vv.tif') as f:
        assert f.crs.to_epsg()==epsg and f.res==(10,10) and f.tags()['source']==url
        vv=f.read(1,masked=True)
        affine=f.transform
        acquisition=f.tags()['datetime']
    def cell(xyz):
        e,n=tr.transform(x0+xyz[:,0],y0+xyz[:,1])
        c,r=(~affine)*(e,n)
        return np.column_stack([np.floor(r),np.floor(c)]).astype(int)
    middle=ts.left_stamp_ns+(ts.right_stamp_ns-ts.left_stamp_ns)//2
    centers=cell(pose((middle.to_numpy()-base)*1e-9))
    clouds=[[] for _ in range(len(ts))]
    rcs=[[] for _ in range(len(ts))]
    raw_count=np.zeros(len(ts),dtype=int)
    for side in ['left','right']:
        t=(ts[side+'_stamp_ns'].to_numpy()-base)*1e-9
        trans=matrix('ins_lidar') @ matrix('lidar_radar_'+side)
        rotations=orient(t).as_matrix()
        pos=pose(t)
        for j,k in enumerate(ts.frame_id):
            arr=np.load(io.BytesIO(d[f'radar/{k:04d}_{side}.npy']),allow_pickle=False)
            assert arr.shape[1]==12 and np.array_equal(arr[:,11]==1,arr[:,3]!=16)
            raw_count[j]+=len(arr)
            keep=(arr[:,11]==1)&np.isfinite(arr[:,:3]).all(axis=1)
            xyz=arr[keep,:3].astype(float)
            rcs[j].append(arr[keep,8].astype(float))
            body=xyz @ trans[:3,:3].T + trans[:3,3]
            clouds[j].append(body @ rotations[j].T+pos[j])
    clouds=[np.vstack(b) for b in clouds]
    valid=np.array([len(b) for b in clouds])
    hits=cell(np.vstack(clouds))
    assert (hits>=0).all() and (hits<np.array(vv.shape)).all()
    assert not np.ma.getmaskarray(vv)[tuple(hits.T)].any()
    backscatter=np.concatenate([np.concatenate(frame) for frame in rcs])
    assert np.isfinite(backscatter).all() and len(backscatter)==len(hits)
    sampled=vv[tuple(hits.T)].astype(float)
    assert (sampled>0).all()
    data=pd.DataFrame({'row':hits[:,0],'col':hits[:,1],'rcs':backscatter,
                       'gamma_vv_db':10*np.log10(sampled)})
    grid=data.groupby(['row','col']).agg(n=('rcs','size'),rcs_dbsm=('rcs','median'),
                                          gamma_vv_db=('gamma_vv_db','first')).reset_index()
    grid.to_csv('cells.csv',index=False,float_format='%.10f')
    for threshold in [1,5,20]:
        g=grid[grid.n>=threshold]
        print('min detections',threshold,'cells',len(g),'Spearman',g.rcs_dbsm.corr(g.gamma_vv_db,method='spearman'))
    cells=[set(map(tuple,part.tolist())) for part in np.split(hits,np.cumsum(valid)[:-1])]
    print('Sentinel-1',acquisition,'valid pixels',vv.count())
    print('Record UTC',pd.to_datetime(middle.iloc[[0,-1]],unit='ns',utc=True).to_list())
    print('RTK',sum(matched.gnss_status==2),'scans',len(cells),'raw',sum(raw_count),'valid',sum(valid),'distinct cells',len(set.union(*cells)))
    out=pd.DataFrame({'frame_id':ts.frame_id,'time_utc':pd.to_datetime(middle,unit='ns',utc=True),
                      'rtk_fix':(matched.gnss_status.values==2).astype(int),'raw_points':raw_count,
                      'valid_points':valid,'occupied':list(map(len,cells))})
    return out,cells,centers,vv,middle.to_numpy()

def measure(out,cells,centers,times):
    # Only end frames preceded by 24 consecutive pairs, with gaps no larger than 0.3 s.
    def inside(points,center):
        r,c=center
        return sum(r-16<=y<r+16 and c-16<=x<c+16 for y,x in points)
    out['single_32']=[inside(s,c) for s,c in zip(cells,centers)]
    multi=[]; durations=[]
    for i in range(len(cells)):
        if i<24 or max(np.diff(times[i-24:i+1]))>300000000:
            multi.append(None); durations.append(None)
        else:
            window=set.union(*cells[i-24:i+1])
            multi.append(inside(window,centers[i]))
            durations.append((times[i]-times[i-24])/1e9)
    out['group_32']=pd.array(multi,dtype='Int64')
    out['duration_s']=durations
    out.to_csv('frames.csv',index=False,float_format='%.7f')
    pairs=out.dropna().copy()
    pairs['extra_32']=pairs.group_32-pairs.single_32
    assert (pairs.extra_32>=0).all()
    print('All frames\n',out[['valid_points','occupied','single_32']].describe().to_string())
    print('Matched subset\n',pairs[['single_32','group_32','extra_32','duration_s']].describe().to_string())
    print('Fraction of 32x32 (%)',pairs[['single_32','group_32']].median().astype(float).to_numpy()*100/1024)
    print('Median change in percentage points',pairs.extra_32.median()*100/1024)
    return pairs

if __name__=='__main__':
    out,cells,centers,vv,times=project(opened())
    pairs=measure(out,cells,centers,times)
    # Show a frame closest to the two marginal medians. Ties go to the earliest frame.
    err=(pairs.single_32-pairs.single_32.median()).abs()+(pairs.group_32-pairs.group_32.median()).abs()
    i=int(err.idxmin())
    y,x=centers[i]-16
    def mask(points):
        return np.array([[int((a,b) in points) for b in range(x,x+32)] for a in range(y,y+32)])
    example=np.column_stack([mask(cells[i]),mask(set.union(*cells[i-24:i+1])),10*np.log10(vv[y:y+32,x:x+32])])
    print('Example',i,'counts',example[:,:32].sum(),example[:,32:64].sum())
    np.savetxt('example.csv',example,delimiter=',',fmt='%.6g')
