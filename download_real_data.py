"""Download genuinely sourced OSM and Copernicus DEM data for UB FloodSafe.

Run: python download_real_data.py
Requires internet access on the user's computer. Never generates synthetic substitute data.
"""
from __future__ import annotations
import argparse
import json
import math
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

GEOFABRIK = 'https://download.geofabrik.de/asia/mongolia-latest-free.shp.zip'
BUCKETS = [('30m', '10', 'https://copernicus-dem-30m.s3.amazonaws.com'),
           ('90m', '30', 'https://copernicus-dem-90m.s3.amazonaws.com')]
BBOX = (106.82, 47.865, 107.015, 47.99)
LAYERS = {
    'waterways': 'gis_osm_waterways_free_1',
    'buildings': 'gis_osm_buildings_a_free_1',
    'roads': 'gis_osm_roads_free_1'
}
AGENT = 'UB-FloodSafe-educational-research/1.1 (open-data downloader)'


def download(url, target, min_bytes=512):
    target = Path(target)
    if target.exists() and target.stat().st_size >= min_bytes:
        print(f'[cache] {target.name}: {target.stat().st_size / 1e6:.1f} MB')
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')
    print(f'[download] {url}', flush=True)
    req = urllib.request.Request(url, headers={'User-Agent': AGENT})
    try:
        with urllib.request.urlopen(req, timeout=90) as resp, open(part, 'wb') as f:
            while True:
                b = resp.read(1024 * 1024)
                if not b: break
                f.write(b)
        if part.stat().st_size < min_bytes:
            raise ValueError(f'Download incomplete: {part.stat().st_size} bytes')
        part.replace(target)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    print(f'  saved {target} ({target.stat().st_size / 1e6:.1f} MB)', flush=True)
    return target


def osm(raw, cache):
    archive = download(GEOFABRIK, cache/'mongolia-latest-free.shp.zip', min_bytes=1_000_000)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('Geofabrik ZIP integrity check failed')
        members = z.namelist()
        for label, stem in LAYERS.items():
            for ext in ('.shp', '.shx', '.dbf', '.prj', '.cpg'):
                entry = next((n for n in members if Path(n).name.lower() == (stem+ext).lower()), None)
                if entry is None:
                    if ext in ('.shp', '.shx', '.dbf', '.prj'):
                        raise FileNotFoundError(f'{stem}{ext} missing from archive')
                    continue
                outfile = raw/(stem+ext)
                with z.open(entry) as src, open(outfile,'wb') as dst:
                    shutil.copyfileobj(src,dst)
            print(f'[OSM] {label}: {stem}.shp')
    return {'provider':'Geofabrik / OpenStreetMap', 'url':GEOFABRIK, 'layers':list(LAYERS)}


def tile_name(res, lon, lat):
    ns = f'N{lat:02d}_00' if lat>=0 else f'S{abs(lat):02d}_00'
    ew = f'E{lon:03d}_00' if lon>=0 else f'W{abs(lon):03d}_00'
    return f'Copernicus_DSM_COG_{res}_{ns}_{ew}_DEM'


def dem(raw, cache, resolution='30m'):
    import rasterio
    from rasterio.merge import merge
    from rasterio.windows import from_bounds
    from rasterio.windows import transform as window_transform
    from rasterio.warp import transform_bounds
    entries = BUCKETS if resolution == 'auto' else [b for b in BUCKETS if b[0]==resolution]
    if not entries: raise ValueError('Invalid resolution: '+resolution)
    final_error=None
    for label, res, base in entries:
        try:
            tiles=[]
            # The study area crosses longitude 107E, so two adjacent DEM tiles are required.
            for lon in range(math.floor(BBOX[0]), math.ceil(BBOX[2])):
                for lat in range(math.floor(BBOX[1]), math.ceil(BBOX[3])):
                    name=tile_name(res,lon,lat)
                    url=f'{base}/{name}/{name}.tif'
                    tile=download(url, cache/(name+'.tif'), min_bytes=10000)
                    tiles.append(tile)
            datasets=[]
            try:
                datasets=[rasterio.open(str(t)) for t in tiles]
                # Pad the geographic bbox: projected UTM analysis grid can extend beyond its corner coordinates.
                expanded=(BBOX[0]-.025,BBOX[1]-.025,BBOX[2]+.025,BBOX[3]+.025)
                mosaic, transform=merge(datasets,bounds=expanded,resampling=rasterio.enums.Resampling.bilinear)
                if mosaic.shape[1]<4 or mosaic.shape[2]<4:
                    raise ValueError('DEM crop is unexpectedly small')
                profile=datasets[0].profile.copy()
                profile.update(driver='GTiff',height=mosaic.shape[1],width=mosaic.shape[2],
                               count=1,transform=transform,compress='deflate',tiled=True)
                with rasterio.open(raw/'dem.tif','w',**profile) as dst:dst.write(mosaic)
                with rasterio.open(raw/'dem.tif') as check:
                    if check.crs is None or check.bounds.right < BBOX[2]-0.002:
                        raise ValueError('DEM output coverage incomplete')
                print(f'[DEM] {label} cropped to study region: {raw/"dem.tif"}')
            finally:
                for ds in datasets:ds.close()
            return {'provider':'Copernicus DEM AWS Public Dataset', 'resolution':label,
                    'bucket':base, 'source_tiles':[str(t.name) for t in tiles],
                    'note':'DSM (surface elevations), not a hydrologically conditioned bare-earth DTM'}
        except Exception as exc:
            final_error=exc
            print(f'[DEM] {label} failed: {exc}',file=sys.stderr)
            if resolution!='auto':break
    raise RuntimeError('Cannot obtain DEM. Check internet access / tile URLs. '+str(final_error))


def verify(raw):
    import geopandas as gpd
    import rasterio
    metrics={}
    for name,stem in LAYERS.items():
        path=raw/(stem+'.shp')
        if not path.exists():raise FileNotFoundError(str(path))
        # Read only city spatial window; Geofabrik shapefiles are EPSG:4326.
        df=gpd.read_file(path,bbox=BBOX)
        if df.crs is None:raise ValueError(f'{name}: CRS missing')
        if df.crs.to_epsg()!=4326:df=df.to_crs('EPSG:4326')
        n=int(len(df))
        if n==0:raise ValueError(f'{name}: no features in requested area')
        metrics[name]={'count_in_bbox':n,'crs':str(df.crs)}
        print(f'[verify] {name}: {n} features within city bounds')
    with rasterio.open(raw/'dem.tif') as src:
        metrics['dem']={'width':src.width,'height':src.height,'crs':str(src.crs),
                        'bounds':[float(v) for v in src.bounds]}
        if src.crs is None:raise ValueError('DEM missing CRS')
    return metrics


def main():
    ap=argparse.ArgumentParser(description='Download actual OpenStreetMap vectors and Copernicus DEM for Ulaanbaatar GIS')
    ap.add_argument('--raw',default='data/raw')
    ap.add_argument('--cache',default='data/download_cache')
    ap.add_argument('--resolution',choices=['30m','90m','auto'],default='auto')
    ap.add_argument('--skip-osm',action='store_true')
    ap.add_argument('--skip-dem',action='store_true')
    ap.add_argument('--verify-only',action='store_true',help='Only validate existing data/raw files; do not download')
    a=ap.parse_args()
    raw=Path(a.raw);cache=Path(a.cache)
    raw.mkdir(parents=True,exist_ok=True); cache.mkdir(parents=True,exist_ok=True)
    provenance={'downloaded_utc':datetime.now(timezone.utc).isoformat(), 'study_bbox_wgs84':BBOX,
                'disclaimer':'Real source geometries and elevations; educational susceptibility index, NOT official flood risk.'}
    if a.verify_only:
        print(json.dumps(verify(raw),ensure_ascii=False,indent=2))
        return
    if not a.skip_osm:provenance['osm']=osm(raw,cache)
    if not a.skip_dem:provenance['dem']=dem(raw,cache,a.resolution)
    provenance['verification']=verify(raw)
    (raw/'data_sources.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf8')
    print('\nSUCCESS: Real vector/raster inputs ready. Run: python run.py --mode real')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'\nFAILED: {exc}',file=sys.stderr)
        sys.exit(1)
