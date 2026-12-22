import os,json
from pathlib import Path
import rasterio as rio
from rasterio.windows import Window
import numpy as np
from pyproj import Transformer
import urllib.parse,subprocess
from multifly import cfg
item,epsg=cfg['item'],cfg['epsg']
url='https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc/items/'+item
def get(url):
    return json.loads(subprocess.check_output(['curl','-fsSL','--retry','2','--max-time','35',url]))
def _fetch(lon,lat):
    f=get(url)
    assert f['id']==item
    meta=f['properties']
    href=f['assets']['vv']['href']
    signed=get("https://planetarycomputer.microsoft.com/api/sas/v1/sign?"+urllib.parse.urlencode({'href':href}))['href']
    with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='1',CPL_VSIL_CURL_USE_HEAD='NO',GDAL_HTTP_TIMEOUT='24'):
        with rio.open(signed) as src:
            assert src.crs.to_epsg()==epsg and list(src.transform)==meta['proj:transform']
            x,y=Transformer.from_crs(4326,epsg,always_xy=True).transform(lon,lat)
            row,col=src.index(x,y)
            win=Window(col-64,row-64,128,128)
            data=src.read(1,window=win,masked=True)
            print('VV',src.crs,src.shape,src.block_shapes,win,data.count(),data.min(),data.max())
            profile={'driver':'GTiff','count':1,'width':128,'height':128,'dtype':'float32','crs':src.crs,'nodata':src.nodata,'transform':src.window_transform(win),'compress':'deflate'}
            with rio.open('vv.tif','w',**profile) as dst:
                dst.write(data.filled(src.nodata),1)
                dst.update_tags(source=url,datetime=meta['datetime'])

def fetch(lon,lat):
    try:
        _fetch(lon,lat)
    except Exception as exc:
        raise RuntimeError('Could not read Sentinel-1 from Planetary Computer ('+type(exc).__name__+'). Check connectivity or retry.') from None
