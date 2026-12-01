from pathlib import Path
import numpy as np
import rasterio
import pytest
from src.pipeline import demo_layers, risk_grid, analyze_buildings
from src.pro import check_sources, save_analysis_outputs

def test_weight_customization():
    d=demo_layers()
    g=risk_grid(d, weights={'river':100,'elevation':0,'slope':0,'landcover':0})
    assert g['weights']['river']==1
    assert np.allclose(g['risk'],g['components']['river'])

def test_bad_weight():
    with pytest.raises(ValueError):risk_grid(demo_layers(),weights={'river':-1,'elevation':0})

def test_pro_outputs(tmp_path):
    d=demo_layers();g=risk_grid(d);b=analyze_buildings(d,g)
    save_analysis_outputs(d,g,b,tmp_path)
    assert (tmp_path/'building_risk.csv').exists()
    assert (tmp_path/'provenance.json').exists()
    with rasterio.open(tmp_path/'risk_index.tif') as src:
        assert src.crs.to_epsg()==32648
        assert src.width==len(g['xs'])
        assert np.isclose(src.read(1)[0,0],g['risk'][-1,0])

def test_missing_data_status(tmp_path):
    assert len(check_sources(tmp_path))==6
    assert all(s['status']=='Дутуу' for s in check_sources(tmp_path)[:4])
