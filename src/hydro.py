"""Optional drainage and rainfall layers for exploratory GIS analysis.

Drainage geometry coverage must not be equated with drainage-system capacity.
Rainfall raster (if present) is user-supplied accumulated mm for a specified period.
"""
from pathlib import Path
import json
import numpy as np
import geopandas as gpd
from shapely.geometry import box
from shapely.ops import unary_union
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
import rasterio
from .pipeline import BBOX, CRS_METRIC, CRS_GEO, validate

DRAINAGE_NAMES = ['drainage.gpkg', 'drainage.geojson', 'drainage.shp']
RAINFALL_NAMES = ['rainfall_mm.tif', 'rainfall_mm.tiff']


def load_drainage(raw_dir='data/raw', waterways=None):
    """Prefer explicit drainage layer, otherwise filter Geofabrik waterways by fclass.

    Returns (GeoDataFrame, provenance string). No synthetic features; empty on absence.
    """
    raw = Path(raw_dir)
    path = next((raw / name for name in DRAINAGE_NAMES if (raw / name).is_file()), None)
    if path:
        layer = gpd.read_file(path, bbox=BBOX)
        if layer.crs is None:
            raise ValueError(f'{path.name}: CRS missing')
        layer = validate(layer, 'drainage')
        provenance = f'User-provided drainage layer: {path.name}; accuracy/capacity unverified'
    else:
        if waterways is None or waterways.empty or 'fclass' not in waterways.columns:
            empty = gpd.GeoDataFrame(geometry=gpd.GeoSeries([],crs=CRS_METRIC),crs=CRS_METRIC)
            return empty, 'No drainage data; OSM waterways fclass unavailable'
        layer = waterways[waterways['fclass'].astype(str).str.lower().isin(['drain','ditch'])].copy()
        provenance = 'OSM waterway=drain/ditch; incomplete inventory, not underground stormwater network'
    layer = layer[layer.geometry.notna() & ~layer.geometry.is_empty].copy()
    layer = layer[layer.geometry.geom_type.isin(['LineString','MultiLineString'])].copy()
    if layer.empty:
        return layer, provenance + '; no features in study area'
    region = gpd.GeoSeries([box(*BBOX)],crs=CRS_GEO).to_crs(CRS_METRIC).iloc[0]
    layer = layer[layer.intersects(region)].copy()
    if not layer.empty:
        layer['geometry'] = layer.geometry.intersection(region)
        layer = layer[~layer.geometry.is_empty].copy()
    return layer.reset_index(drop=True), provenance


def drainage_coverage(grid, drainage):
    """Return proximity diagnostic, NOT evidence of functioning drainage or flood protection."""
    if drainage is None or drainage.empty:
        return None
    from shapely.geometry import Point
    xs,ys = grid['xs'],grid['ys']
    union = unary_union(drainage.geometry.values)
    distances = np.fromiter((Point(float(x),float(y)).distance(union)
        for y in ys for x in xs),dtype=float,count=len(xs)*len(ys)).reshape((len(ys),len(xs)))
    return distances


def load_rainfall_mm(raw_dir, grid):
    """Resample accumulated rainfall mm to study grid; no spatial detail is created.

    Needs sidecar rainfall_metadata.json with event start/end, measurement unit, source.
    All cells must be finite non-negative. Rainfall is context, not calibrated risk.
    """
    raw=Path(raw_dir)
    path=next((raw/name for name in RAINFALL_NAMES if (raw/name).exists()),None)
    if path is None:return None, None
    meta=raw/'rainfall_metadata.json'
    if not meta.exists():
        raise ValueError('rainfall_mm.tif requires rainfall_metadata.json (source, start_utc, end_utc, unit=mm)')
    info=json.loads(meta.read_text(encoding='utf-8'))
    if info.get('unit') != 'mm' or not all(info.get(k) for k in ['source','start_utc','end_utc']):
        raise ValueError('Rainfall metadata must specify source/start_utc/end_utc and unit=mm')
    xs,ys=grid['xs'],grid['ys']; cell=grid['cell_m']
    dst=np.full((len(ys),len(xs)),np.nan,dtype='float32')
    transform=from_bounds(xs[0]-cell/2,ys[0]-cell/2,xs[-1]+cell/2,ys[-1]+cell/2,len(xs),len(ys))
    with rasterio.open(path) as src:
        if not src.crs:raise ValueError('rainfall raster CRS missing')
        reproject(source=rasterio.band(src,1), destination=dst,
                  src_transform=src.transform, src_crs=src.crs,
                  src_nodata=src.nodata, dst_transform=transform, dst_crs=CRS_METRIC,
                  dst_nodata=np.nan, resampling=Resampling.bilinear)
        info['source_resolution_m_approx']=round(abs(src.res[0])*111320,1) if src.crs.is_geographic else round(abs(src.res[0]),1)
    dst=np.flipud(dst)
    if not np.isfinite(dst).all() or (dst<0).any():
        raise ValueError('Rainfall raster has missing/negative cells over study area')
    return dst, info


def apply_rainfall_scenario(grid, rain, metadata, rainfall_weight_percent):
    """Optional illustrative rainfall overlay on precomputed susceptibility (NOT calibrated flood risk).

    Maximum effect is controlled by user's opt-in weight. A daily mean of 30 mm
    maps to score 1.0; this is a demo sensitivity parameter, NOT a warning threshold.
    """
    weight=float(rainfall_weight_percent)/100.0
    if not 0<=weight<=0.4:raise ValueError('Rainfall scenario weight must be 0–40%')
    out=dict(grid)
    if weight==0:
        return out
    if rain is None or not np.isfinite(rain).all() or np.any(rain<0) or rain.shape!=grid['risk'].shape:
        raise ValueError('Valid rainfall GeoTIFF matching the study grid is required')
    days=int(metadata.get('n_days',0))
    if not days:
        # fixed single-period file; metadata may be user-supplied, enforce explicit duration
        from datetime import datetime
        start=datetime.fromisoformat(metadata['start_utc'].replace('Z','+00:00'))
        end=datetime.fromisoformat(metadata['end_utc'].replace('Z','+00:00'))
        days=max(1,(end-start).days+1)
    rain_score=np.clip(rain/float(days)/30.,0,1)
    out['risk']=(1-weight)*grid['risk']+weight*rain_score
    out['weights']={k:v*(1-weight) for k,v in grid['weights'].items()}
    out['weights']['rainfall']=weight
    out['components']={**grid['components'],'rainfall':rain_score}
    out['rainfall_status']='illustrative sensitivity analysis, NOT calibrated flood risk'
    return out
