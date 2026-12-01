"""Educational flood susceptibility GIS prototype.
Never use output for emergency evacuation or hydraulic flood prediction.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import geopandas as gpd
from shapely.geometry import Point, LineString, box
from shapely.ops import unary_union
from pyproj import Transformer
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
import networkx as nx
import folium
from folium.plugins import Fullscreen, MiniMap

CRS_GEO = 'EPSG:4326'
CRS_METRIC = 'EPSG:32648'  # Ulaanbaatar central area UTM 48N
BBOX = (106.82, 47.865, 107.015, 47.99)
WEIGHTS = {'river': .35, 'elevation': .25, 'slope': .20, 'landcover': .20}
LABELS = {'demo':'СУРГАЛТЫН DEMO — БОДИТ ЭРСДЭЛ БИШ', 'real':'БОДИТ НЭЭЛТТЭЙ ӨГӨГДӨЛ — СУРГАЛТЫН ИНДЕКС'}


def study_area():
    return gpd.GeoSeries([box(*BBOX)],crs=CRS_GEO).to_crs(CRS_METRIC).iloc[0]


def validate(gdf, name):
    if gdf.empty: raise ValueError(f'{name}: өгөгдөл хоосон байна')
    if gdf.crs is None: raise ValueError(f'{name}: координатын систем (CRS) байхгүй')
    return gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].to_crs(CRS_METRIC)


def demo_layers():
    """Explicitly synthetic demonstration geometries, NOT observed/OSM features."""
    region = study_area(); x0,y0,x1,y1=region.bounds
    w=x1-x0;h=y1-y0
    river1=LineString([(x0+.15*w,y0+.95*h),(x0+.31*w,y0+.70*h),(x0+.43*w,y0+.51*h),(x0+.49*w,y0+.27*h),(x0+.62*w,y0+.06*h)])
    river2=LineString([(x0+.03*w,y0+.21*h),(x0+.29*w,y0+.25*h),(x0+.63*w,y0+.22*h),(x0+.96*w,y0+.19*h)])
    waterways=gpd.GeoDataFrame({'name':['DEMO гол 1','DEMO гол 2']},geometry=[river1,river2],crs=CRS_METRIC)
    rng=np.random.default_rng(20261103)
    pts=[]
    for i in range(180):
        cx=x0+rng.uniform(.04,.96)*w;cy=y0+rng.uniform(.06,.94)*h
        s=rng.uniform(35,95)
        pts.append(box(cx-s/2,cy-s/2,cx+s/2,cy+s/2))
    buildings=gpd.GeoDataFrame({'name':[f'DEMO барилга {i+1}' for i in range(len(pts))]},geometry=pts,crs=CRS_METRIC)
    roads=[]
    for i in range(13):
        yy=y0+(i+1)/14*h
        roads.append(LineString([(x0+.02*w, yy),(x0+.98*w, yy)]))
    for i in range(15):
        xx=x0+(i+1)/16*w
        roads.append(LineString([(xx,y0+.02*h),(xx,y0+.98*h)]))
    roads=gpd.GeoDataFrame({'name':[f'DEMO зам {i+1}' for i in range(len(roads))]},geometry=roads,crs=CRS_METRIC)
    return {'waterways':waterways,'buildings':buildings,'roads':roads}


def load_real_layers(raw_dir):
    raw=Path(raw_dir)
    patterns={'waterways':['gis_osm_waterways_free_1.shp','waterways.geojson','waterways.gpkg'],
              'buildings':['gis_osm_buildings_a_free_1.shp','buildings.geojson','buildings.gpkg'],
              'roads':['gis_osm_roads_free_1.shp','roads.geojson','roads.gpkg']}
    result={}
    for name,choices in patterns.items():
        path=next((raw / p for p in choices if (raw/p).exists()),None)
        if path is None: raise FileNotFoundError(f'{name}: data/raw/ дотор {choices} файлын аль нэгийг байрлуулна уу')
        # Geofabrik Shapefiles are EPSG:4326. User-provided GPKG can be in a different CRS.
        gdf=gpd.read_file(path) if path.suffix.lower()=='.gpkg' else gpd.read_file(path,bbox=BBOX)
        gdf=validate(gdf,name)
        gdf=gdf[gdf.intersects(study_area())].copy()
        if gdf.empty: raise ValueError(f'{name}: судалгааны бүсэд объект олдсонгүй')
        result[name]=gdf.reset_index(drop=True)
    from .hydro import load_drainage
    result['drainage'],result['drainage_source']=load_drainage(raw, result['waterways'])
    return result


def risk_grid(layers, mode='demo', raw_dir='data/raw', cell_m=180, weights=None):
    area=study_area(); x0,y0,x1,y1=area.bounds
    xs=np.arange(x0+cell_m/2,x1,cell_m)
    ys=np.arange(y0+cell_m/2,y1,cell_m)
    X,Y=np.meshgrid(xs,ys)
    union=unary_union(layers['waterways'].geometry.values)
    # Distance in meters: metric CRS EPSG 32648
    river_dist=np.array([Point(float(x),float(y)).distance(union) for x,y in zip(X.ravel(),Y.ravel())]).reshape(X.shape)
    river_score=np.exp(-river_dist/500.)
    if mode=='demo':
        # An intentionally artificial surface for functionality demos only.
        elev=1330+.003*(Y-y0)+.002*(X-x0)+7*np.sin((X-x0)/1100)*np.cos((Y-y0)/1300)
        elev=elev-16*np.exp(-(river_dist/280)**2)
    else:
        file=next((Path(raw_dir)/p for p in ['dem.tif','dem.tiff'] if (Path(raw_dir)/p).exists()),None)
        if file is None: raise FileNotFoundError('real mode-д data/raw/dem.tif (DEM GeoTIFF) шаардлагатай')
        with rasterio.open(file) as src:
            elev=np.full(X.shape,np.nan,dtype='float32')
            dst_transform=from_bounds(xs[0]-cell_m/2,ys[0]-cell_m/2,xs[-1]+cell_m/2,ys[-1]+cell_m/2,len(xs),len(ys))
            reproject(source=rasterio.band(src,1),destination=elev,src_transform=src.transform,src_crs=src.crs,
                      dst_transform=dst_transform,dst_crs=CRS_METRIC,resampling=Resampling.bilinear,dst_nodata=np.nan)
            # Rasterio row 0 is at top (north), grid Y rows increase south -> north
            elev=np.flipud(elev)
        if not np.isfinite(elev).all(): raise ValueError('DEM нь судалгааны бүсийг бүрэн хамрахгүй эсвэл NoData ихтэй байна')
    gy,gx=np.gradient(elev,cell_m)
    slope=np.degrees(np.arctan(np.hypot(gx,gy)))
    p10,p90=np.percentile(elev,[10,90]); elow=np.clip((p90-elev)/(p90-p10+1e-9),0,1)
    slope_score=1-np.clip(slope/25.,0,1)  # flatter surface => higher susceptibility proxy
    components={'river':river_score,'elevation':elow,'slope':slope_score}
    lc_status='Not supplied'
    if mode=='demo':
        # Artificial land-cover proxy: NOT remotely sensed classification
        land=np.where((np.sin(X/490)+np.cos(Y/670))>0, .75,.30)
        components['landcover']=land;lc_status='DEMO synthetic pattern'
    else:
        lcpath=next((Path(raw_dir)/p for p in ['landcover.tif','landcover.tiff'] if (Path(raw_dir)/p).exists()),None)
        if lcpath:
            with rasterio.open(lcpath) as src:
                land_raw=np.zeros(X.shape,dtype='uint8')
                dst_transform=from_bounds(xs[0]-cell_m/2,ys[0]-cell_m/2,xs[-1]+cell_m/2,ys[-1]+cell_m/2,len(xs),len(ys))
                reproject(source=rasterio.band(src,1),destination=land_raw,src_transform=src.transform,src_crs=src.crs,
                          dst_transform=dst_transform,dst_crs=CRS_METRIC,resampling=Resampling.nearest)
                land_raw=np.flipud(land_raw)
            if (land_raw==0).any(): raise ValueError('Landcover raster дутуу/NoData байна')
            # ESA WorldCover codes: 50 built-up, 80 water, 10 trees, 20 shrubs, 30 grass, 40 cropland etc.
            lcmap={10:.15,20:.35,30:.40,40:.55,50:.85,60:.65,70:.30,80:1.,90:.55,95:.25,100:.40}
            land=np.array([lcmap.get(int(v),.5) for v in land_raw.ravel()]).reshape(land_raw.shape)
            components['landcover']=land;lc_status='ESA WorldCover / user-provided GeoTIFF'
    applied = dict(WEIGHTS if weights is None else weights)
    if any(k not in WEIGHTS for k in applied) or any(not np.isfinite(v) or v < 0 for v in applied.values()):
        raise ValueError('Weights must be finite nonnegative values for known components')
    total=sum(applied.get(k, 0) for k in components)
    if total <= 0: raise ValueError('Available risk component weights must sum to more than zero')
    risk=sum(applied.get(k, 0)*v for k,v in components.items())/total
    return dict(xs=xs,ys=ys,risk=risk,elevation=elev,slope=slope,river_dist=river_dist,
                weights={k:applied.get(k,0)/total for k in components},components=components,landcover_status=lc_status,
                cell_m=cell_m,mode=mode)


def sample_risk(point,grid):
    xi=int(np.argmin(np.abs(grid['xs']-point.x)))
    yi=int(np.argmin(np.abs(grid['ys']-point.y)))
    return float(grid['risk'][yi,xi])


def classify(score):
    return 'Өндөр' if score>=.62 else ('Дунд' if score>=.40 else 'Бага')


def analyze_buildings(layers,grid):
    b=layers['buildings'].copy()
    b['risk_score']=[round(sample_risk(g.centroid,grid),3) for g in b.geometry]
    b['risk_class']=b.risk_score.map(classify)
    river=unary_union(layers['waterways'].geometry.values)
    b['river_m']=[round(g.distance(river),1) for g in b.geometry]
    return b


def make_routing_graph(roads,grid):
    """Noding at intersections, only for small study clips; not a validated road-navigation network."""
    lines=[]
    for geom in roads.geometry:
        if geom.geom_type=='LineString':lines.append(geom)
        elif geom.geom_type=='MultiLineString':lines.extend(list(geom.geoms))
    if not lines:return nx.Graph()
    unified=unary_union(lines)
    segments=[]
    if unified.geom_type=='LineString':segments=[unified]
    elif unified.geom_type=='MultiLineString':segments=list(unified.geoms)
    else:segments=[g for g in getattr(unified,'geoms',[]) if g.geom_type=='LineString']
    G=nx.Graph()
    for line in segments:
        coords=list(line.coords)
        for a,b in zip(coords[:-1],coords[1:]):
            u=(round(a[0],2),round(a[1],2));v=(round(b[0],2),round(b[1],2))
            if u==v:continue
            mid=Point((a[0]+b[0])/2,(a[1]+b[1])/2)
            r=sample_risk(mid,grid)
            dist=Point(u).distance(Point(v))
            G.add_edge(u,v,length=dist,risk=r,weight=dist*(1+3*r))
    return G


def propose_route(G,start,end):
    if len(G)==0:raise ValueError('Замын сүлжээ хоосон байна')
    nodes=list(G.nodes)
    s=min(nodes,key=lambda p:(p[0]-start.x)**2+(p[1]-start.y)**2)
    t=min(nodes,key=lambda p:(p[0]-end.x)**2+(p[1]-end.y)**2)
    if not nx.has_path(G,s,t):raise nx.NetworkXNoPath('Сонгосон цэгүүдийн хооронд замын холболт алга')
    path=nx.shortest_path(G,s,t,weight='weight')
    length=sum(G[u][v]['length'] for u,v in zip(path,path[1:]))
    return LineString(path) if len(path)>1 else Point(path[0]),round(length,1)


def result_summary(layers,buildings,grid):
    risk=grid['risk']
    counts={label:int((buildings.risk_class==label).sum()) for label in ['Өндөр','Дунд','Бага']}
    cells={label:int((np.vectorize(classify)(risk)==label).sum()) for label in ['Өндөр','Дунд','Бага']}
    drainage=layers.get('drainage')
    return {'drainage_feature_count':int(len(drainage)) if drainage is not None else 0,
            'drainage_provenance':layers.get('drainage_source','No recorded drainage layer'),
            'mode':grid['mode'],'disclaimer':LABELS[grid['mode']],
            'building_total':len(buildings),'building_risk_counts':counts,'grid_cell_counts':cells,
            'high_risk_area_km2':round(cells['Өндөр']*(grid['cell_m']**2)/1e6,3),
            'weights_applied':grid['weights'],'landcover_status':grid['landcover_status'],
            'limitations':['Сургалтын харьцангуй мэдрэг байдлын индекс; бодит үерийн усны гүн/хязгаар биш',
                           'Жингүүд баталгаажсан эмпирик коэффициент биш','Маршрут нь албан ёсны нүүлгэн шилжүүлэх заавар биш']}


def make_map(layers,buildings,grid,savepath):
    fmap=folium.Map(location=[47.923,106.925],zoom_start=12,tiles='OpenStreetMap',control_scale=True)
    fg_drain=folium.FeatureGroup(name='Ус зайлуулах суваг (бүрэн бус OSM)',show=False)
    fg_r=folium.FeatureGroup(name='Гол, горхи',show=True)
    fg_b=folium.FeatureGroup(name='Барилгын эрсдэл',show=True)
    fg_ro=folium.FeatureGroup(name='Зам',show=False)
    fg_zone=folium.FeatureGroup(name='Эрсдэлийн нүдэн зураг',show=True)
    fg_rain=folium.FeatureGroup(name='Хур тунадасны нийлбэр (мм, бүдүүн нарийвчлал)',show=False)
    conv=Transformer.from_crs(CRS_METRIC,CRS_GEO,always_xy=True)
    colors={'Өндөр':'#d93c48','Дунд':'#edaf3a','Бага':'#46a87c'}
    step=grid['cell_m']/2
    for j in range(len(grid['ys'])):
        for i in range(len(grid['xs'])):
            x=float(grid['xs'][i]);y=float(grid['ys'][j]);score=float(grid['risk'][j,i])
            a,b=conv.transform(x-step,y-step);c,d=conv.transform(x+step,y+step)
            folium.Rectangle([(b,a),(d,c)],color=None,fill=True,fill_color=colors[classify(score)],
                             fill_opacity=.32,weight=0,tooltip=f'Индекс: {score:.3f} | {classify(score)}').add_to(fg_zone)
    for geom in layers['waterways'].geometry:
        parts=[geom] if geom.geom_type=='LineString' else list(geom.geoms) if geom.geom_type=='MultiLineString' else []
        for part in parts:
            coords=[(conv.transform(x,y)[1],conv.transform(x,y)[0]) for x,y in part.coords]
            if len(coords)>1: folium.PolyLine(coords,color='#177dd1',weight=4,tooltip='Гол / горхи').add_to(fg_r)
    for geom in layers['roads'].geometry:
        parts=[geom] if geom.geom_type=='LineString' else list(geom.geoms) if geom.geom_type=='MultiLineString' else []
        for part in parts:
            coords=[(conv.transform(x,y)[1],conv.transform(x,y)[0]) for x,y in part.coords]
            folium.PolyLine(coords,color='#697b91',weight=1.5).add_to(fg_ro)
    drainage=layers.get('drainage')
    if drainage is not None and not drainage.empty:
        for geom in drainage.geometry:
            parts=[geom] if geom.geom_type=='LineString' else list(geom.geoms) if geom.geom_type=='MultiLineString' else []
            for part in parts:
                coords=[(conv.transform(x,y)[1],conv.transform(x,y)[0]) for x,y in part.coords]
                if len(coords)>1:
                    folium.PolyLine(coords,color='#9333ea',weight=3,dash_array='5,5',
                        tooltip='OSM ус зайлуулах суваг/шуудуу (гүйцэтгэл баталгаажаагүй)').add_to(fg_drain)
    # Limit HTML marker rendering for browser performance; retain ALL buildings in output GeoJSON and statistics.
    shown_buildings=buildings if len(buildings)<=3500 else buildings.iloc[np.linspace(0,len(buildings)-1,3500,dtype=int)]
    for _,r in shown_buildings.iterrows():
        c=r.geometry.centroid;lon,lat=conv.transform(c.x,c.y)
        folium.CircleMarker([lat,lon],radius=3,color=colors[r.risk_class],fill=True,fill_opacity=.85,
                            popup=f'Эрсдэл: {r.risk_class}<br>Индекс: {r.risk_score:.3f}<br>Гол хүртэл: {r.river_m:.1f} м').add_to(fg_b)
    rain_path=grid.get('rainfall_path')
    if rain_path and Path(rain_path).is_file():
        with rasterio.open(rain_path) as rain_ds:
            rainfall_arr=rain_ds.read(1,masked=True)
            # Draw source coarse cells only; do not portray rainfall at DEM/grid resolution.
            for row in range(rain_ds.height):
                for col in range(rain_ds.width):
                    value=rainfall_arr[row,col]
                    if np.ma.is_masked(value) or not np.isfinite(value):continue
                    left,bottom=rain_ds.transform*(col,row+1)
                    right,top=rain_ds.transform*(col+1,row)
                    v=float(value)
                    color='#b3e5fc' if v<15 else '#4fc3f7' if v<35 else '#1976d2' if v<70 else '#4a148c'
                    folium.Rectangle([(bottom,left),(top,right)],color='#0b4f86',weight=.5,
                        fill=True,fill_color=color,fill_opacity=.42,
                        tooltip=f'Түүхэн хур тунадасны нийлбэр: {v:.1f} мм').add_to(fg_rain)
    for layer in [fg_zone,fg_r,fg_ro,fg_drain,fg_b,fg_rain]:layer.add_to(fmap)
    title=LABELS[grid['mode']]
    marker_note=f' | Харуулсан барилга: {len(shown_buildings)}/{len(buildings)}'
    html=f'<div style="position:fixed;top:12px;left:60px;z-index:9999;background:white;padding:12px 17px;border-radius:8px;border:2px solid #d97706;font-family:sans-serif;font-size:13px;max-width:390px"><b>UB FloodSafe</b><br>{title}{marker_note}<br>⚠ СУРГАЛТЫН ҮНЭЛГЭЭ, АВРАХ ШИЙДВЭРТ АШИГЛАХГҮЙ</div>'
    fmap.get_root().html.add_child(folium.Element(html))
    folium.LayerControl(collapsed=False).add_to(fmap)
    Fullscreen().add_to(fmap)
    out=Path(savepath);out.parent.mkdir(parents=True,exist_ok=True)
    fmap.save(str(out));return out


def export_outputs(layers,grid,buildings,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    buildings[['risk_score','risk_class','river_m','geometry']].to_crs(CRS_GEO).to_file(out/'buildings_risk.geojson',driver='GeoJSON')
    with open(out/'summary.json','w',encoding='utf8') as f: json.dump(result_summary(layers,buildings,grid),f,ensure_ascii=False,indent=2)
    make_map(layers,buildings,grid,out/'risk_map.html')
    return out
