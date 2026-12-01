"""Validated GIS dataset diagnostics and GeoTIFF/CSV exports."""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.crs import CRS
from .pipeline import CRS_METRIC, result_summary

REQUIRED = {
    'Гол, горхи': ['gis_osm_waterways_free_1.shp','waterways.geojson','waterways.gpkg'],
    'Барилга': ['gis_osm_buildings_a_free_1.shp','buildings.geojson','buildings.gpkg'],
    'Зам': ['gis_osm_roads_free_1.shp','roads.geojson','roads.gpkg'],
    'DEM': ['dem.tif','dem.tiff'],
}

def check_sources(raw_dir='data/raw'):
    raw=Path(raw_dir)
    status=[]
    for name,choices in REQUIRED.items():
        found=next((raw/file for file in choices if (raw/file).is_file()),None)
        row={'layer':name,'status':'Бэлэн' if found else 'Дутуу','path':str(found) if found else '',
             'size_mb':round(found.stat().st_size/1e6,2) if found else 0}
        if found and found.suffix.lower()=='.shp':
            missing=[ext for ext in ('.dbf','.shx','.prj') if not found.with_suffix(ext).is_file()]
            if missing:
                row['status']='Дутуу';row['details']='Missing '+', '.join(missing)
        if found and name=='DEM':
            try:
                with rasterio.open(found) as r:
                    row.update(crs=str(r.crs),width=r.width,height=r.height,nodata=str(r.nodata))
                    if r.crs is None or r.count<1:row['status']='Алдаатай'
            except Exception as exc:row.update(status='Алдаатай',details=str(exc))
        status.append(row)
    drainage=next((raw/name for name in ['drainage.geojson','drainage.gpkg','drainage.shp'] if (raw/name).exists()),None)
    status.append({'layer':'Ус зайлуулах (сонголтот)', 'status':'Бэлэн' if drainage else 'OSM-ээс шалгана',
                   'path':str(drainage) if drainage else '', 'size_mb':round(drainage.stat().st_size/1e6,2) if drainage else 0})
    rainfall=raw/'rainfall_mm.tif'
    status.append({'layer':'Хур тунадас (сонголтот)', 'status':'Бэлэн' if rainfall.exists() else 'Оруулаагүй',
                   'path':str(rainfall) if rainfall.exists() else '', 'size_mb':round(rainfall.stat().st_size/1e6,2) if rainfall.exists() else 0})
    return status

def save_analysis_outputs(layers,grid,buildings,out_dir):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    cell=float(grid['cell_m'])
    xs=grid['xs'];ys=grid['ys']
    transform=from_origin(float(xs[0]-cell/2),float(ys[-1]+cell/2),cell,cell)
    raster=grid['risk'][::-1,:].astype('float32')
    with rasterio.open(out/'risk_index.tif','w',driver='GTiff',width=raster.shape[1],height=raster.shape[0],
                       count=1,dtype='float32',crs=CRS.from_string(CRS_METRIC),transform=transform,
                       nodata=-9999,compress='deflate') as dst:
        dst.write(raster,1)
        dst.update_tags(description='Educational flood susceptibility, NOT inundation probability',mode=grid['mode'])
    columns=['risk_score','risk_class','river_m']
    extra=[c for c in ['name','osm_id','code','fclass'] if c in buildings.columns]
    buildings[extra+columns].to_csv(out/'building_risk.csv',index=False,encoding='utf-8-sig')
    source_manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
        'data_mode':grid['mode'],'risk_model':'Weighted spatial susceptibility index',
        'crs':CRS_METRIC,'resolution_m':cell,'weights':grid['weights'],
        'raw_data_status':check_sources(),
        'warnings':['Not validated with measured flood extents or hydraulic simulation',
                    'DEM is a surface model and may contain urban structures',
                    'Do not use for warnings or evacuation decisions']}
    drainage=layers.get('drainage')
    if drainage is not None and not drainage.empty:
        drainage.to_crs('EPSG:4326').to_file(out/'drainage_inventory.geojson',driver='GeoJSON')
    source_manifest['drainage']={'features':len(drainage) if drainage is not None else 0,
        'source':layers.get('drainage_source','No drainage layer'),
        'caveat':'Mapping coverage does not measure pipe capacity, maintenance, or absence'}
    (out/'provenance.json').write_text(json.dumps(source_manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return out
