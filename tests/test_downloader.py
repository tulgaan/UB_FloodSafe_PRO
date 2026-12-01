from download_real_data import tile_name,LAYERS,BBOX

def test_ub_dem_tiles():
    assert tile_name('10',106,47)=='Copernicus_DSM_COG_10_N47_00_E106_00_DEM'
    assert tile_name('10',107,47)=='Copernicus_DSM_COG_10_N47_00_E107_00_DEM'
    assert BBOX[0] < 107 < BBOX[2]

def test_expected_osm_layers():
    assert set(LAYERS)=={'buildings','waterways','roads'}
