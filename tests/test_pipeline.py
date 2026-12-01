import numpy as np
import geopandas as gpd
import pytest
from src.pipeline import demo_layers,risk_grid,analyze_buildings,study_area,classify,make_routing_graph,propose_route
from shapely.geometry import Point

def test_demo_layers_crs_and_counts():
    d=demo_layers()
    assert len(d['buildings'])==180
    assert all(x.crs.to_epsg()==32648 for x in d.values())

def test_grid_normalized_and_nonempty():
    g=risk_grid(demo_layers())
    assert np.isfinite(g['risk']).all()
    assert g['risk'].min()>=0 and g['risk'].max()<=1
    assert abs(sum(g['weights'].values())-1)<1e-10

def test_building_classes():
    d=demo_layers(); b=analyze_buildings(d,risk_grid(d))
    assert len(b)==180
    assert set(b.risk_class).issubset({'Өндөр','Дунд','Бага'})
    assert (b.river_m>=0).all()

def test_classes():
    assert classify(.1)=='Бага'
    assert classify(.4)=='Дунд'
    assert classify(.62)=='Өндөр'

def test_route_graph():
    d=demo_layers();g=risk_grid(d);G=make_routing_graph(d['roads'],g)
    assert G.number_of_nodes()>0
    nodes=list(G.nodes)
    route,dist=propose_route(G,Point(nodes[0]),Point(nodes[-1]))
    assert dist>0

def test_real_missing_data():
    from src.pipeline import load_real_layers
    with pytest.raises(FileNotFoundError):load_real_layers('/nonexistent/floodsafe')

def test_real_file_import_and_dem_flow(tmp_path):
    import rasterio
    from rasterio.transform import from_bounds
    from src.pipeline import load_real_layers
    d=demo_layers()
    for name,layer in d.items():
        layer.to_crs('EPSG:4326').to_file(tmp_path/f'{name}.geojson',driver='GeoJSON')
    data=np.add.outer(np.linspace(1390,1300,170),np.linspace(0,25,170)).astype('float32')
    with rasterio.open(tmp_path/'dem.tif','w',driver='GTiff',height=170,width=170,count=1,dtype='float32',crs='EPSG:4326',
                       transform=from_bounds(106.75,47.8,107.1,48.05,170,170),nodata=-9999) as dst:dst.write(data,1)
    layers=load_real_layers(tmp_path)
    grid=risk_grid(layers,'real',tmp_path)
    assert 'landcover' not in grid['weights']
    assert abs(sum(grid['weights'].values())-1)<1e-9
    assert np.isfinite(grid['risk']).all()
