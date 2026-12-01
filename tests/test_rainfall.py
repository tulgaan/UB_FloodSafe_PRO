import io
import json
import zipfile
import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from src.rainfall import fetch_nasa_imerg,fetch_era5_land,DownloadError
from src.hydro import load_rainfall_mm,apply_rainfall_scenario
from src.pipeline import risk_grid,demo_layers

class FakeResponse:
    def __init__(self,url,content=None,kind='text/html',payload=None):
        self.url=url
        self.content=content or b''
        self.text=self.content.decode('utf-8') if kind=='text/html' else ''
        self.headers={'content-type':kind}
        self.payload=payload
    def raise_for_status(self):return None
    def json(self):return self.payload

class NASASession:
    def __init__(self,fail=False):
        a=np.full((2,4),120,dtype=np.uint16)
        with MemoryFile() as mem:
            with mem.open(driver='GTiff',height=2,width=4,count=1,dtype='uint16',crs='EPSG:4326',
                transform=from_origin(106.7,48.1,.12,.20),nodata=65535) as ds:
                ds.write(a,1)
            tiff=mem.read()
        data=io.BytesIO()
        with zipfile.ZipFile(data,'w') as z:z.writestr('my.total.accum.tif',tiff)
        self.zip=data.getvalue();self.fail=fail
    def get(self,url,**kwargs):
        if url.endswith('/gis/'):
            return FakeResponse(url,b'<a href="3B-DAY-GIS.MS.MRG.3IMERG.20230705-S000000-E235959.0000.V07B.zip">FILE</a>')
        if self.fail:raise ValueError('network down')
        return FakeResponse(url,self.zip,'application/zip')

class EraSession:
    def __init__(self,invalid=False):self.invalid=invalid
    def get(self,url,params=None,**kwargs):
        vals=[2.0]*24
        if self.invalid:vals[0]=None
        return FakeResponse(url,b'','application/json',{'hourly':{'precipitation':vals},'hourly_units':{'precipitation':'mm'}})

def test_nasa_real_zip_scaled_and_geo(tmp_path):
    meta=fetch_nasa_imerg('2023-07-05','2023-07-05',tmp_path,session=NASASession())
    with rasterio.open(tmp_path/'rainfall_mm.tif') as ds:
        arr=ds.read(1)
        assert arr.shape[0]>=2 and arr.shape[1]>=2
        assert np.all(arr==12)
    assert meta['source'].startswith('NASA') and meta['scale_counts_to_mm']==.1
    assert meta['n_days']==1
    assert (tmp_path/'rainfall_24h.tif').is_file()
    assert not (tmp_path/'rainfall_72h.tif').exists()

def test_era5_actual_api_shape_and_metadata(tmp_path):
    meta=fetch_era5_land('2023-07-05','2023-07-05',tmp_path,session=EraSession())
    assert meta['n_days']==1 and 'ERA5-Land' in meta['source']
    with rasterio.open(tmp_path/'rainfall_mm.tif') as ds:
        assert ds.read(1).shape==(3,3)
        assert np.allclose(ds.read(1),48)
    assert (tmp_path/'rainfall_24h.tif').exists()
    g=risk_grid(demo_layers())
    rainfall, m=load_rainfall_mm(tmp_path,g)
    assert rainfall.shape==g['risk'].shape
    assert np.isfinite(rainfall).all()
    combined=apply_rainfall_scenario(g,rainfall,m,20)
    assert np.allclose(combined['risk'],.8*g['risk']+.2*np.clip(rainfall/30,0,1))
    assert 'rainfall' not in g['weights']
    assert abs(sum(combined['weights'].values())-1)<1e-8

def test_bad_api_does_not_write_partial(tmp_path):
    with pytest.raises(DownloadError):
        fetch_era5_land('2023-07-05','2023-07-05',tmp_path,session=EraSession(invalid=True))
    assert not (tmp_path/'rainfall_mm.tif').exists()

def test_missing_rainfall_rejected(tmp_path):
    g=risk_grid(demo_layers())
    with pytest.raises(ValueError):
        apply_rainfall_scenario(g,None,{},20)
    assert np.array_equal(apply_rainfall_scenario(g,None,{},0)['risk'],g['risk'])
