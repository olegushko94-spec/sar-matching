"""A descriptive choice of a working plane, without a vertical datum transformation."""
from pathlib import Path
import sys,numpy as np
from air import save,D
def check(root):
    f=next((root/'LaserPointCloudData').glob('*.pcd'))
    with f.open('rb') as fd:
        hdr={}
        while True:
            line=fd.readline().decode('ascii').strip()
            k,*values=line.split()
            hdr[k]=values
            if k=='DATA':break
        assert hdr['DATA']==['binary'] and hdr['FIELDS'][8]=='z' and hdr['POINTS']==['49204290']
        assert hdr['SIZE']==['4']*9+['1'] and hdr['COUNT']==['1']*9+['4']
        a=np.memmap(fd,offset=fd.tell(),mode='r',dtype='<f4').reshape(-1,10)[::100,8].copy()
        heights,n=np.unique(np.rint(a).astype(int),return_counts=True)
        print('PCD records sampled',len(a),'rounded mode',heights[n.argmax()])
        assert heights[n.argmax()]==11
        save('height_counts.csv','rounded_z count',list(zip(heights,n)))
if __name__=='__main__':check(Path(sys.argv[1]))
