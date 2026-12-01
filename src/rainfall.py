"""Historical precipitation acquisition. No synthetic rainfall is created.

NASA IMERG Final GIS daily accumulation is stored at 0.1 mm / digital count.
Open-Meteo ERA5-Land is a separate reanalysis dataset, not NASA observations.
Neither is a street-scale rain gauge or verified flood inundation estimate.
"""
from __future__ import annotations
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse
import io
import json
import tempfile
import zipfile
import numpy as np
import requests
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from rasterio.windows import from_bounds, transform as window_transform
from .pipeline import BBOX

NASA_BASE = 'https://arthurhouhttps.pps.eosdis.nasa.gov/gpmdata/'
# Projected study envelope is slightly larger than the geographic polygon bbox.
# Provide a one-cell halo so every risk-grid center has a rainfall observation.
RAIN_BOUNDS = (BBOX[0]-.10, BBOX[1]-.10, BBOX[2]+.10, BBOX[3]+.10)
ERA_API = 'https://archive-api.open-meteo.com/v1/archive'

class DownloadError(RuntimeError):
    pass

class _Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':
            d=dict(attrs)
            if d.get('href'): self.links.append(d['href'])

def _dates(start,end, limit=31):
    a,b=date.fromisoformat(start),date.fromisoformat(end)
    n=(b-a).days+1
    if n<1 or n>limit: raise ValueError(f'Period must cover 1–{limit} days')
    if b >= datetime.now(timezone.utc).date():
        raise ValueError('Historical rainfall period must end before today UTC')
    return [a+timedelta(days=i) for i in range(n)]

def _destination(raw):
    path=Path(raw);path.mkdir(parents=True,exist_ok=True);return path

def _save_windows(raw, totals, metadata):
    """Write 24/48/72 hour accumulation rasters for the end of the selected interval."""
    raw=Path(raw)
    # A new time period replaces old window files; avoid stale values.
    for hours in (24,48,72):
        previous=raw/f'rainfall_{hours}h.tif'
        if previous.exists():previous.unlink()
    for hours,arr in totals.items():
        if not np.isfinite(arr).all() or (arr<0).any():
            raise DownloadError(f'{hours}h rainfall raster contains invalid values')
        _,_,_,_=RAIN_BOUNDS
        west,south,east,north=RAIN_BOUNDS
        h,w=arr.shape
        with rasterio.open(raw/f'rainfall_{hours}h.tif','w',driver='GTiff',count=1,
           width=w,height=h,dtype='float32',crs='EPSG:4326',
           transform=from_origin(west,north,(east-west)/w,(north-south)/h),
           nodata=-9999,compress='deflate') as ds:
            ds.write(arr.astype('float32'),1)

def _save_grid(array, raw, source, start, end, resolution, extra):
    """Atomic results; only published after all requested timesteps succeeded."""
    if not np.isfinite(array).all() or np.any(array<0):
        raise DownloadError('Rainfall includes missing or negative cells: not saving partial results')
    raw=_destination(raw)
    dest=raw/'rainfall_mm.tif'
    meta=raw/'rainfall_metadata.json'
    tmp=dest.with_suffix('.tif.tmp')
    # WGS84 regular grid, north-up; starts at fixed 0.1 degree grid alignment.
    west,south,east,north=RAIN_BOUNDS
    height,width=array.shape
    transform=from_origin(west,north,(east-west)/width,(north-south)/height)
    try:
        with rasterio.open(tmp,'w',driver='GTiff',width=width,height=height,count=1,
            dtype='float32',crs='EPSG:4326',transform=transform,compress='deflate',nodata=-9999) as ds:
            ds.write(array.astype('float32'),1)
        # metadata should be written before replacement; old files remain on failure
        detail={'source':source,'start_utc':start+'T00:00:00Z',
                'end_utc':end+'T23:59:59Z','unit':'mm',
                'source_resolution':resolution,'spatial_extent_lonlat':list(RAIN_BOUNDS),
                'method':'Accumulated observed-estimate/reanalysis; source native resolution retained conceptually',
                **extra}
        metatmp=meta.with_suffix('.json.tmp');metatmp.write_text(json.dumps(detail,ensure_ascii=False,indent=2),encoding='utf-8')
        tmp.replace(dest);metatmp.replace(meta)
    finally:
        if tmp.exists():tmp.unlink()
    return detail

def _session():
    s=requests.Session();s.headers.update({'User-Agent':'UB-FloodSafe-Research/1.0 (historical GIS data)'})
    # requests automatically reads ~/.netrc, if a NASA PPS user configured one.
    return s

def _request(s,url,timeout=80):
    try:
        r=s.get(url,timeout=timeout)
        r.raise_for_status()
        if 'login' in r.url.lower() or 'text/html' in r.headers.get('content-type','').lower() and url.endswith('.zip'):
            raise DownloadError('NASA PPS authentication required. Register at registration.pps.eosdis.nasa.gov and configure ~/.netrc.')
        return r
    except requests.RequestException as exc:
        raise DownloadError(f'Download failed: {url} ({exc})') from exc

def _daily_zip(s,day):
    directory=f'{NASA_BASE}{day:%Y/%m/%d}/gis/'
    r=_request(s,directory)
    links=_Links();links.feed(r.text)
    candidates=[urljoin(r.url,x) for x in links.links
        if '3B-DAY-GIS.' in x.upper() and f'{day:%Y%m%d}' in x and x.lower().endswith('.zip') and 'V07' in x.upper()]
    if not candidates: raise DownloadError(f'NASA IMERG V07 GIS daily ZIP absent or directory inaccessible: {directory}')
    return sorted(candidates)[-1]

def _nasa_day(s,day,bounds):
    url=_daily_zip(s,day)
    response=_request(s,url,timeout=150)
    if not zipfile.is_zipfile(io.BytesIO(response.content)):
        raise DownloadError(f'Invalid NASA ZIP on {day}: {url}')
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        files=[n for n in archive.namelist() if n.lower().endswith('.total.accum.tif')]
        if len(files)!=1: raise DownloadError(f'{day}: expected one .total.accum.tif, found {len(files)}')
        # Extract only the single numeric accumulation tif, no arbitrary ZIP extraction paths.
        with tempfile.NamedTemporaryFile(suffix='.tif') as tmp:
            with archive.open(files[0]) as src:
                shutil_copy(src,tmp)
            tmp.flush()
            with rasterio.open(tmp.name) as ds:
                if not ds.crs: raise DownloadError('IMERG GeoTIFF CRS missing')
                return ds, url

def shutil_copy(source,dest):
    import shutil
    shutil.copyfileobj(source,dest)

def fetch_nasa_imerg(start,end,raw='data/raw',progress=None, session=None):
    """Fetch daily Final V07 GIS (PPS registration may be required); convert counts/10 to mm.

    Crop directly to a fixed ~0.1-degree WGS84 grid over study bounds. Each day
    must be present; otherwise raise and do not write the output.
    """
    days=_dates(start,end,limit=15)
    west,south,east,north=RAIN_BOUNDS
    # output grid with fixed edges; 4x2 here (source ~0.1°, NOT block-level detail)
    width=max(1,int(np.ceil((east-west)/.1)))
    height=max(1,int(np.ceil((north-south)/.1)))
    transform=from_origin(west,north,(east-west)/width,(north-south)/height)
    total=np.zeros((height,width),dtype='float64')
    s=session or _session()
    urls=[]; daily=[]
    for index,day in enumerate(days):
        url=_daily_zip(s,day)
        response=_request(s,url,timeout=180)
        try:
            z=zipfile.ZipFile(io.BytesIO(response.content))
        except zipfile.BadZipFile as exc:
            raise DownloadError(f'Invalid daily IMERG ZIP for {day}: {exc}') from exc
        with z:
            paths=[p for p in z.namelist() if p.lower().endswith('.total.accum.tif')]
            if len(paths)!=1: raise DownloadError(f'{day}: exactly one accumulation TIFF required, found {len(paths)}')
            with tempfile.NamedTemporaryFile(suffix='.tif') as temp:
                with z.open(paths[0]) as a:shutil_copy(a,temp)
                temp.flush()
                with rasterio.open(temp.name) as src:
                    if not src.crs:raise DownloadError(f'{day}: missing source CRS')
                    arr=np.full((height,width),np.nan,dtype='float32')
                    # nearest: do not fabricate fine spatial variation
                    reproject(source=rasterio.band(src,1),destination=arr,
                        src_transform=src.transform,src_crs=src.crs,src_nodata=src.nodata,
                        dst_transform=transform,dst_crs='EPSG:4326',dst_nodata=np.nan,
                        resampling=Resampling.nearest)
                    if not np.isfinite(arr).all() or (arr<0).any() or np.any(arr>=65535):
                        raise DownloadError(f'{day}: missing/invalid accumulation values in study area')
                    daily.append(arr.astype('float64')/10.0)
                    total += daily[-1]
        urls.append(url)
        if progress:progress(index+1,len(days))
    result=_save_grid(total,raw,'NASA GPM IMERG Final Run V07 GIS daily accumulations',start,end,
        '0.1 degree (~10 km)',{'n_days':len(days),'data_urls':urls,'scale_counts_to_mm':0.1,
            'dataset_type':'multi-satellite precipitation estimate','hourly_windows_available':False})
    windows={24*k:np.sum(daily[-k:],axis=0) for k in (1,2,3) if len(daily)>=k}
    _save_windows(raw,windows,result)
    return result

def _positions(n=3):
    west,south,east,north=RAIN_BOUNDS
    return [((north-(j+.5)*(north-south)/n),(west+(i+.5)*(east-west)/n))
            for j in range(n) for i in range(n)]

def fetch_era5_land(start,end,raw='data/raw',progress=None,session=None):
    """Fetch historical ERA5-Land via Open-Meteo, sampled at grid locations.

    API provides reanalysis time series for coordinates, not satellite IMERG.
    Source ERA5-Land native resolution ~9km; 3x3 output grid is only a visualization.
    """
    days=_dates(start,end,limit=31)
    positions=_positions(3)
    s=session or _session()
    values=[]; window_values={24:[],48:[],72:[]}
    for i,(lat,lon) in enumerate(positions):
        try:
            r=s.get(ERA_API,params={'latitude':round(lat,5),'longitude':round(lon,5),
                'start_date':start,'end_date':end,'hourly':'precipitation',
                'models':'era5','timezone':'UTC'},timeout=60)
            r.raise_for_status()
            payload=r.json()
        except (requests.RequestException,ValueError) as exc:
            raise DownloadError(f'ERA5-Land API request failed: {exc}') from exc
        if payload.get('error'):
            raise DownloadError('ERA5-Land API error: '+str(payload.get('reason','unknown')))
        hourly=payload.get('hourly') or {}
        vals=hourly.get('precipitation')
        expected=24*len(days)
        if not isinstance(vals,list) or len(vals)!=expected or any(v is None for v in vals):
            raise DownloadError(f'ERA5-Land returned {len(vals) if vals else 0} hourly precipitation records, expected {expected}')
        unit=(payload.get('hourly_units') or {}).get('precipitation')
        if unit!='mm':raise DownloadError(f'ERA5-Land unexpected unit: {unit!r}')
        total=float(np.sum(np.asarray(vals,dtype='float64')))
        if not np.isfinite(total) or total<0:raise DownloadError('ERA5-Land negative/missing cumulative precipitation')
        values.append(total)
        for hours in (24,48,72):
            if len(vals)>=hours:
                window_values[hours].append(float(np.sum(np.asarray(vals[-hours:],dtype='float64'))))
        if progress:progress(i+1,len(positions))
    grid=np.asarray(values,dtype='float64').reshape(3,3)
    result=_save_grid(grid,raw,'Copernicus ERA5 via Open-Meteo Historical Archive API',start,end,
        '~9 km native reanalysis (3x3 sampled coordinates; resampling is not higher resolution)',
        {'n_days':len(days),'dataset_type':'reanalysis, not NASA IMERG',
         'api':ERA_API,'samples_lonlat':[[lon,lat] for lat,lon in positions],
         'sampled_total_mm':values,'hourly_windows_available':True})
    _save_windows(raw,{hours:np.asarray(values,dtype='float64').reshape(3,3)
        for hours,values in window_values.items() if len(values)==9},result)
    return result
