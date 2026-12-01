import json
from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString
import pytest
from src.pipeline import CRS_METRIC, demo_layers, risk_grid
from src.hydro import load_drainage, drainage_coverage, load_rainfall_mm


def test_osm_drainage_types(tmp_path):
    lines=gpd.GeoDataFrame({'fclass':['drain','ditch','river']}, geometry=[
        LineString([(500000,5300000),(500100,5300100)]),
        LineString([(500100,5300100),(500200,5300200)]),
        LineString([(500200,5300200),(500300,5300300)])],crs=CRS_METRIC)
    # Incoming fallback is filtered purely by actual class, never counts rivers as drains.
    dr,origin=load_drainage(tmp_path,lines)
    assert len(dr)<=2
    assert 'OSM' in origin


def test_missing_drainage_returns_empty(tmp_path):
    dr,origin=load_drainage(tmp_path)
    assert dr.empty and 'No drainage' in origin


def test_explicit_drainage_layer(tmp_path):
    x=gpd.GeoDataFrame({'id':[1]},geometry=[LineString([(106.90,47.90),(106.92,47.92)])],crs='EPSG:4326')
    x.to_file(tmp_path/'drainage.geojson',driver='GeoJSON')
    dr,src=load_drainage(tmp_path)
    assert len(dr)==1 and dr.crs.to_epsg()==32648
    assert 'User-provided' in src


def test_rainfall_needs_metadata(tmp_path):
    d=demo_layers();grid=risk_grid(d)
    assert load_rainfall_mm(tmp_path,grid)==(None,None)
    a=tmp_path/'rainfall_mm.tif'
    with rasterio.open(a,'w',driver='GTiff',height=2,width=2,count=1,crs='EPSG:4326',
        transform=from_origin(106,48,1,1),dtype='float32',nodata=-9999) as dst:
        dst.write(np.ones((2,2),dtype='float32'),1)
    with pytest.raises(ValueError,match='metadata'):
        load_rainfall_mm(tmp_path,grid)
