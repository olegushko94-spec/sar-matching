"""Check tabulated results without downloading data or installing any packages."""
from collections import defaultdict
import csv, statistics, math
from pathlib import Path

def ranks(values):
    groups=defaultdict(list)
    for ix,v in enumerate(values):
        groups[v].append(ix)
    offset=0
    result=[0]*len(values)
    for _,ids in sorted(groups.items()):
        for i in ids:
            result[i]=offset+(len(ids)+1)/2
        offset+=len(ids)
    return result

def read(path):
    with open(path,encoding='utf-8') as f:
        return list(csv.DictReader(f))

for folder, n, total, nvalid, m, a, b, count, rho in [
    ('scene_3_prior',2214,745855,626198,1668,72,136,773,0.557165142),
    ('scene_4',1930,714078,581549,1527,77,152,847,0.467834324),
    ('scene_3',2214,745855,626198,1668,71,136,769,0.710354381)]:
    root=Path(__file__).resolve().parent/folder
    frames,cells=read(root/'frames.csv'),read(root/'cells.csv')
    assert len(frames)==n and len(cells)==count
    assert sum(int(row['raw_points']) for row in frames)==total
    assert sum(int(row['valid_points']) for row in frames)==nvalid==sum(int(row['n']) for row in cells)
    assert all(int(row['rtk_fix'])==1 for row in frames)
    selected=[row for row in frames if row['group_32']]
    single=[int(row['single_32']) for row in selected]
    aggregate=[int(row['group_32']) for row in selected]
    assert len(selected)==m and statistics.median(single)==a and statistics.median(aggregate)==b
    print(folder,'windows',m,'medians',a,b,'duration',statistics.median(float(row['duration_s']) for row in selected))
    for threshold in [1,5,20]:
        selected_cells=[row for row in cells if int(row['n'])>=threshold]
        x,y=[ranks([float(r[field]) for r in selected_cells]) for field in ['rcs_dbsm','gamma_vv_db']]
        corr=statistics.correlation(x,y)
        if threshold==1:
            assert abs(rho-corr)<1e-8
        print('  min.',threshold,'n',len(x),'Spearman',round(corr,6))
print('Verified all three pairings.')
