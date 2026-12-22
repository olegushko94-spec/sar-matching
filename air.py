"""One-scene, relative alignment check on real SAR. The local plane is not ground truth."""
from pathlib import Path
import numpy as np
import hashlib,sys,csv
from PIL import Image
from collections import namedtuple
D=Path(__file__).resolve().parent
M=namedtuple('View','file h w near dr da q origin unit right')
CHANNELS=['T1R1','T1R2','T2R1','T2R2']
HEIGHTS=[11,9,13]
def save(path,names,rows):
    with (D/path).open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(names.split());w.writerows(rows)
def readmeta(folder,i,c):
    f=folder/f'ID{i}'/f'ID{i}_{c}.dat'
    a=np.fromfile(f,'<f8'); p=a[9:].reshape(3,-1).T
    ch,h,w,near,dr,da,fd,v,wl=a[:9]
    assert ch==CHANNELS.index(c)+1 and len(p)==int(h)
    e=p[-1,:2]-p[0,:2];e=e/np.linalg.norm(e)
    assert np.abs((p[:,:2]-p[0,:2])-np.arange(h)[:,None]*da*e).max()<0.05
    assert np.ptp(p[:,2])<0.05
    return M(f.with_suffix('.tif'),int(h),int(w),near,dr,da,fd*wl/(2*v),p[0],e,np.array([e[1],-e[0]]))
def project(m,x,y,z):
    a=x-m.origin[0];b=y-m.origin[1]
    cross=a*m.right[0]+b*m.right[1]
    along=a*m.unit[0]+b*m.unit[1]
    assert cross.min()>0
    r=np.sqrt((cross**2+(m.origin[2]-z)**2)/(1-m.q**2))
    return (along-m.q*r)/m.da,(r-m.near)/m.dr
def unproject(m,row,col,z):
    r=m.near+m.dr*col
    return m.origin[:2]+(row*m.da+m.q*r)*m.unit+np.sqrt((1-m.q*m.q)*r*r-(m.origin[2]-z)**2)*m.right
def centres(md):
    C=np.array([unproject(m,(m.h-1)/2,(m.w-1)/2,11) for (i,c),m in md.items() if c=='T1R1'])
    ox,oy=np.round(C.mean(axis=0),-1).astype(int)
    # Use the same non-overlapping query squares in all channels, headings and height checks.
    good=[]
    for y in range(oy+64,oy-65,-32):
        for x in range(ox-64,ox+65,32):
            ok=True
            for m in md.values():
                for z in HEIGHTS:
                    r,c=project(m,x+np.array([-32,32,-32,32]),y+np.array([-32,-32,32,32]),z)
                    if min(r)<0 or max(r)>m.h-1 or min(c)<0 or max(c)>m.w-1:ok=False
            if ok: good.append((x,y))
    return good
def bilinear(a,y,x):
    i,j=np.floor(y).astype(int),np.floor(x).astype(int)
    assert i.min()>=0 and j.min()>=0 and i.max()+1<a.shape[0] and j.max()+1<a.shape[1]
    b,d=x-j,y-i
    return (1-d)*((1-b)*a[i,j]+b*a[i,j+1])+d*((1-b)*a[i+1,j]+b*a[i+1,j+1])
def raster(m,amp,C,z):
    # Average log(1 + amplitude) over a 4x4 subgrid for every 0.5 m pixel.
    yg,xg=np.indices((512,512));xg=(xg-255.5)*.125;yg=(255.5-yg)*.125
    out=[]
    for x,y in C:
        yy,xx=project(m,x+xg,y+yg,z)
        r=bilinear(amp,yy,xx).reshape(128,4,128,4).mean((1,3))
        out.append(r)
    return np.array(out)
def zncc(ref,q):
    n=q.shape[0]
    q=q-q.mean();q/=np.linalg.norm(q)
    def sums(a):
        s=np.pad(a.cumsum(0).cumsum(1),((1,0),(1,0)))
        return s[n:,n:]+s[:-n,:-n]-s[:-n,n:]-s[n:,:-n]
    var=sums(ref**2)-sums(ref)**2/(n*n)
    assert var.min()>0
    top=np.fft.irfft2(np.fft.rfft2(ref)*np.fft.rfft2(q,s=ref.shape,axes=(0,1)).conj())
    return top[:65,:65]/np.sqrt(var)
def metrics(ref,q,test=False):
    v=zncc(ref,q)
    i,j=np.unravel_index(v.argmax(),v.shape)
    if test:
        for y,x in [(i,j),(32,32),(0,0),(64,64)]:
            assert abs(np.corrcoef(q.ravel(),ref[y:y+64,x:x+64].ravel())[0,1]-v[y,x])<1.e-9
    yy,xx=np.ogrid[:65,:65]
    g=v[i,j]-v[(yy-i)**2+(xx-j)**2>25].max()
    d=float(np.hypot(i-32,j-32))
    return j-32,32-i,v[32,32],v[i,j],g,d,int(d<=2),int(g>=.05)
def main(src):
    md={(i,c):readmeta(src,i,c) for i in range(8) for c in CHANNELS}
    C=centres(md);assert C
    print('centres',C,flush=True)
    hashes=[]
    cubes={z:{} for z in HEIGHTS}
    for key,m in md.items():
        for f in [m.file,m.file.with_suffix('.dat')]:
            hashes.append([f.relative_to(src).as_posix(),hashlib.sha256(f.read_bytes()).hexdigest()])
        with Image.open(m.file) as im:amp=np.log1p(np.asarray(im,dtype=np.float64))
        assert amp.shape==(m.h,m.w)
        for z in HEIGHTS:
            for y,x in [(0,0),(m.h/2,m.w/2),(m.h-1,m.w-1)]:
                assert np.max(np.abs(np.array(project(m,*unproject(m,y,x,z),z))-[y,x]))<1.e-7
            cubes[z][key]=raster(m,amp,C,z)
    hfile=D/'air_sha256.csv'
    if hfile.exists():
        with hfile.open() as f:assert list(csv.reader(f))[1:]==hashes
    else:save(hfile,'filename sha256',hashes)
    rows=[]; displaced=[]
    for z,cube in cubes.items():
        for i in range(8):
            for j in range(8):
                angle=float(np.degrees(np.arccos(np.clip(md[i,'T1R1'].unit@md[j,'T1R1'].unit,-1,1))))
                for c in CHANNELS[1:]:
                    for k,(x,y) in enumerate(C):
                        a=cube[i,'T1R1'][k]
                        b=cube[j,c][k]
                        if k==0:
                            control=metrics(a,a[32:96,32:96])
                            assert control[:2]==(0,0) and abs(control[3]-1)<1.e-9
                        for sx,sy in ([(0,0),(16,16),(-16,16),(16,-16),(-16,-16)] if z==11 else [(0,0)]):
                            # For nonzero offsets make a matched two-sided test by symmetrically
                            # moving both crops in opposite directions. Their relative shift is (sx,sy).
                            ax,ay=sx//2,-sy//2
                            v=metrics(a,b[32+ay:96+ay,32+ax:96+ax],k==0 and sx==0)
                            u=metrics(b,a[32-ay:96-ay,32-ax:96-ax])
                            # Forward result in A relative to the centre of the reverse template in A.
                            # Reverse result in B relative to the centre of the forward template in B.
                            forward=(v[0]+ax,v[1]-ay)
                            reverse=(u[0]-ax,u[1]+ay)
                            disp=float(np.hypot(forward[0]-sx,forward[1]-sy))
                            res=float(np.hypot(forward[0]+reverse[0],forward[1]+reverse[1]))
                            keep=int(v[-1] and res<=2)
                            r=[z,i,j,c,round(angle,5),k,x,y,sx,sy,*forward,v[2],v[3],v[4],disp,int(disp<=2),v[-1],*reverse,res,keep]
                            (rows if not sx else displaced).append(r)
    header='height ref view channel angle square x y shift_e shift_n east_px north_px centre_score peak gap5 displacement_px within2 accepted back_e back_n residual_px reciprocal'
    save('air.csv',header,rows)
    save('offsets.csv',header,displaced)
    print('comparisons',len(rows),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
