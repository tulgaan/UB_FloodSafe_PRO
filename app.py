"""UB FloodSafe PRO · research-grade exploratory dashboard, not a safety service.
Run: python -m streamlit run app.py
"""
from pathlib import Path
import io
import json
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.components.v1 import html
from src.pipeline import (demo_layers,load_real_layers,risk_grid,analyze_buildings,
                          result_summary,make_map,CRS_METRIC,CRS_GEO)
from src.pro import check_sources,save_analysis_outputs
from src.hydro import drainage_coverage,load_rainfall_mm,apply_rainfall_scenario
from src.rainfall import fetch_nasa_imerg,fetch_era5_land,DownloadError

st.set_page_config(page_title='UB FloodSafe PRO',page_icon='🌊',layout='wide',initial_sidebar_state='expanded')
st.markdown("""<style>
/* Core layout */
.block-container {padding-top: 1.8rem; max-width: 1560px; padding-bottom: 3rem;}
[data-testid="stAppViewContainer"] {background: #F7FAFC; color: #172B3A;}
[data-testid="stSidebar"] {background: #E9F1F5; border-right: 1px solid #D4E1E8;}
[data-testid="stSidebar"] * {color: #172B3A;}
[data-testid="stSidebar"] [data-baseweb="input"] input {color: #172B3A !important;}
[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #D6E2EA; padding: 18px 20px;
  border-radius: 14px; box-shadow: 0 2px 9px rgba(19, 48, 66, .045);
}
[data-testid="stMetric"] [data-testid="stMetricLabel"] * {color: #456477 !important;}
[data-testid="stMetric"] [data-testid="stMetricValue"] * {color: #14384D !important;}
[data-testid="stTabs"] [role="tablist"] {border-bottom: 1px solid #D4E1E8;}
[data-testid="stTabs"] button[role="tab"] {font-weight: 600;}
h1, h2, h3 {letter-spacing: -.025em;}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner='GIS өгөгдлийг уншиж байна…')
def get_layers(mode, raw_dir):
    return demo_layers() if mode=='demo' else load_real_layers(raw_dir)

@st.cache_data(show_spinner='Газарзүйн шинжилгээ тооцоолж байна…',max_entries=5)
def compute(mode, raw_dir,cell_m,river,elevation,slope,landcover,rainfall_weight,rainfall_version):
    layers=get_layers(mode,raw_dir)
    weights={'river':river,'elevation':elevation,'slope':slope,'landcover':landcover}
    grid=risk_grid(layers,mode,raw_dir,cell_m,weights=weights)
    if rainfall_weight and mode=='real':
        rainfall,meta=load_rainfall_mm(raw_dir,grid)
        if rainfall is None:
            raise ValueError('Хур тунадасны бодит raster байхгүй. Өгөгдөл татах хэсэгт татна уу.')
        grid=apply_rainfall_scenario(grid,rainfall,meta,rainfall_weight)
        grid['rainfall_path']=str(Path(raw_dir)/'rainfall_mm.tif')
    elif mode=='real' and (Path(raw_dir)/'rainfall_mm.tif').exists():
        grid['rainfall_path']=str(Path(raw_dir)/'rainfall_mm.tif')
    buildings=analyze_buildings(layers,grid)
    return grid,buildings

st.title('🌊 UB FloodSafe PRO')
st.caption('Улаанбаатар · Үерт өртөмтгий байдлын орон зайн үнэлгээ · GIS судалгааны платформ')
st.info('Үерт өртөмтгий байдлын харьцангуй индекс · Албан ёсны үерийн прогноз биш.')

with st.sidebar:
    st.header('Төслийн удирдлага')
    mode=st.radio('Өгөгдлийн горим',['real','demo'],format_func=lambda m:'🌍 Бодит OSM + DEM' if m=='real' else '🧪 DEMO (зохиомол)',index=0)
    raw_dir=st.text_input('Өгөгдлийн хавтас','data/raw')
    st.divider()
    st.subheader('Шинжилгээний тохиргоо')
    cell_m=st.select_slider('Grid нүдний хэмжээ (м)',options=[90,120,180,240,300],value=180)
    st.caption('Өндөр нарийвчлал = удаан боловсруулалт. Бодит хэмжилтийн нарийвчлал гэсэн үг биш.')
    st.subheader('Жингийн тохиргоо')
    river=st.slider('Голын ойр байдал',0,100,35)
    elevation=st.slider('Нам дор газрын оноо',0,100,25)
    slope=st.slider('Газрын налуу',0,100,20)
    landcover=st.slider('Газрын бүрхэвч (файл байвал)',0,100,20)
    st.caption('Хоосон өгөгдлийн жин автоматаар бусад хүчин зүйлд хуваарилагдана.')
    st.subheader('Хур тунадасны хувилбар')
    rain_weight=st.slider('Хур тунадасны жин (%)',0,40,0,5,
        help='Туршилтын нөлөөллийн шинжилгээ. Баталгаажсан үерийн эрсдэлийн коэффициент биш.')
    st.caption('0% = үндсэн индекс өөрчлөгдөхгүй. Бодит хур тунадасны файл шаардлагатай.')
    st.divider()
    st.caption('Мэдээлэл: OpenStreetMap / Copernicus DEM. Индексийн жин нь туршилтын параметр.')

source_status=check_sources(raw_dir)
if mode=='real' and any(r['status']!='Бэлэн' for r in source_status if r['layer'] in ['Гол, горхи','Барилга','Зам','DEM']):
    st.warning('REAL горимын зарим өгөгдөл байхгүй эсвэл бүрэн бус байна. Доорх «Өгөгдөл» хэсэгт шалгаарай.')

try:
    layers=get_layers(mode,raw_dir)
    rain_file=Path(raw_dir)/'rainfall_mm.tif'
    rain_meta=Path(raw_dir)/'rainfall_metadata.json'
    rain_version=(rain_file.stat().st_mtime_ns if rain_file.exists() else None,
                  rain_meta.stat().st_mtime_ns if rain_meta.exists() else None)
    grid,buildings=compute(mode,raw_dir,cell_m,river,elevation,slope,landcover,rain_weight,rain_version)
    summary=result_summary(layers,buildings,grid)
except Exception as exc:
    st.error(f'Шинжилгээ эхлүүлэх боломжгүй: {exc}')
    st.info('data/raw/ дотор *.shp (дагалдах .dbf, .shx, .prj) болон dem.tif байх ёстой. Эсвэл DEMO горим сонгоно уу.')
    st.dataframe(pd.DataFrame(source_status),hide_index=True,use_container_width=True)
    st.stop()

counts=summary['building_risk_counts']
c1,c2,c3,c4=st.columns(4)
c1.metric('Боловсруулсан барилга',f"{summary['building_total']:,}")
c2.metric('Өндөр индексийн барилга',f"{counts['Өндөр']:,}")
c3.metric('Өндөр индексийн нүдний талбай',f"{summary['high_risk_area_km2']:.2f} км²")
c4.metric('Grid нарийвчлал',f'{cell_m} м')
if mode=='demo':st.warning('DEMO: Бүх геометр болон өндөршил зохиомол. Бодит Улаанбаатарын судалгааны үр дүн биш.')
else:st.success('REAL: OSM газрын объект + Copernicus DEM ашиглаж байна. Индекс нь баталгаажсан үерийн зураглал биш.')

tab_map,tab_analytics,tab_drain,tab_data,tab_methods=st.tabs(['🗺 Газрын зураг','📊 Статистик','💧 Ус зайлуулах ба хур тунадас','🗃 Өгөгдөл ба таталт','🔬 Арга зүй'])
with tab_map:
    st.caption('Барилгуудын зөвхөн төлөөлөх хэсгийг интерактив зураг дээр харуулна. Статистикт бүх барилга орсон.')
    out=Path('outputs')/f'{mode}_pro_web_map.html'
    with st.spinner('Газрын зураг бэлдэж байна…'):
        make_map(layers, buildings, grid, out)
    html(out.read_text(encoding='utf-8'),height=680,scrolling=False)
    st.download_button('HTML газрын зураг татах',out.read_bytes(),file_name='ub_floodsafe_map.html',mime='text/html')

with tab_analytics:
    a,b=st.columns(2)
    with a:
        st.subheader('Барилгын эрсдэлийн ангилал')
        st.bar_chart(pd.DataFrame({'Барилгын тоо':counts}),horizontal=True)
        st.caption('Эрсдэлийн хувь биш; индексийн босгоор ангилсан барилгын тоо.')
    with b:
        st.subheader('Тооцоололд хэрэглэсэн жин')
        st.dataframe(pd.DataFrame([{'Үзүүлэлт':k,'Жин (%)':round(v*100,2)} for k,v in grid['weights'].items()]),hide_index=True,use_container_width=True)
        st.subheader('Grid статистик')
        st.dataframe(pd.DataFrame({'Үзүүлэлт':['Дундаж индекс','Хамгийн бага','Хамгийн их'],
           'Утга':[round(float(np.mean(grid['risk'])),3),round(float(np.min(grid['risk'])),3),round(float(np.max(grid['risk'])),3)]}),hide_index=True)
    st.subheader('Барилгын дэлгэрэнгүй')
    category=st.multiselect('Ангиллаар шүүх',['Өндөр','Дунд','Бага'],default=['Өндөр','Дунд','Бага'])
    filtered=buildings[buildings['risk_class'].isin(category)]
    cols=[c for c in ['name','osm_id','risk_class','risk_score','river_m'] if c in filtered.columns]
    st.dataframe(filtered[cols].head(1000),hide_index=True,use_container_width=True)
    st.caption(f'{len(filtered):,} барилга шүүлтэд орсон · эхний 1,000 мөрийг үзүүлэв')
    st.download_button('Шүүсэн барилгын CSV татах',filtered[cols].to_csv(index=False).encode('utf-8-sig'),file_name='selected_buildings.csv',mime='text/csv')

with tab_drain:
    st.subheader('Ус зайлуулах сүлжээний зураглал ба өгөгдлийн бүрэн байдал')
    st.info('OSM drain/ditch нь ил сувгийн бүрэн бус бүртгэл. Далд шугам, хоолойн хүчин чадал, бөглөрөл, засварын нөхцөлийг илэрхийлэхгүй. Бүртгэлгүй = шугамгүй гэсэн дүгнэлт хийхгүй.')
    drainage=layers.get('drainage')
    st.metric('Судалгааны талбайд бүртгэгдсэн сувгийн объект', len(drainage) if drainage is not None else 0)
    st.caption(layers.get('drainage_source','DEMO — бодит ус зайлуулах сүлжээ байхгүй'))
    if mode=='real' and drainage is not None and not drainage.empty:
        lengths=drainage.geometry.length.sum()/1000
        st.metric('Бүртгэгдсэн суваг/шуудууны урт',f'{lengths:.2f} км')
        proximity=drainage_coverage(grid,drainage)
        if proximity is not None:
            st.metric('Grid нүдний төвийн суваг хүртэлх медиан зай',f'{np.median(proximity):.0f} м')
            st.caption('Энэ бол зөвхөн зурагласан объект хүртэлх зай, хамгаалалтын чанарын үнэлгээ биш.')
        st.download_button('Ус зайлуулах GeoJSON',drainage.to_crs('EPSG:4326').to_json().encode('utf-8'),
                           file_name='drainage_inventory.geojson',mime='application/geo+json')
    st.divider()
    st.subheader('Түүхэн хур тунадасны өгөгдөл')
    st.caption('NASA IMERG Final V07 GIS эсвэл Copernicus ERA5-Land (Open-Meteo API). Аль аль нь бодит өгөгдлийн бүтээгдэхүүн, гэхдээ нэг эх сурвалж биш.')
    if mode=='demo':
        st.warning('Хур тунадасны таталт болон тооцоог REAL горимд хийнэ.')
    else:
        d1,d2=st.columns(2)
        with d1:
            begin=st.date_input('Эхлэх өдөр',value=pd.Timestamp('2023-07-01').date(),key='rain_start')
        with d2:
            finish=st.date_input('Дуусах өдөр',value=pd.Timestamp('2023-07-10').date(),key='rain_end')
        provider=st.radio('Өгөгдлийн эх сурвалж',
            ['NASA GPM IMERG Final V07 — бүртгэл шаардлагатай байж болно',
             'Copernicus ERA5-Land — Open-Meteo API'],index=1)
        st.caption('IMERG: ~10 км; ERA5-Land: ~9 км. Жижиг талбайн нарийвчилсан хур тунадасны хэмжилт биш.')
        if st.button('Бодит хур тунадасны өгөгдөл татах',type='primary'):
            progress=st.progress(0)
            def on_progress(done,total):progress.progress(done/total)
            try:
                with st.spinner('Албан ёсны өгөгдөл авч, GeoTIFF боловсруулж байна…'):
                    if provider.startswith('NASA'):
                        metadata=fetch_nasa_imerg(begin.isoformat(),finish.isoformat(),raw_dir,progress=on_progress)
                    else:
                        metadata=fetch_era5_land(begin.isoformat(),finish.isoformat(),raw_dir,progress=on_progress)
                st.success('Бодит хур тунадасны raster татагдлаа. Шинжилгээг шинэчлэхийн тулд хуудсыг дахин ажиллуулна.')
                st.cache_data.clear()
                st.rerun()
            except Exception as exc:
                st.error(f'Таталт амжилтгүй: {exc}')
                if provider.startswith('NASA'):
                    st.info('NASA PPS архивт бүртгүүлж, өөрийн ~/.netrc нэвтрэлтийн мэдээллээ тохируулна. Эсвэл ERA5-Land сонгоно.')
        try:
            rainfall, metadata=load_rainfall_mm(raw_dir,grid)
            if rainfall is None:
                st.info('Хур тунадасны бодит raster одоогоор алга. Дээрх татах товчийг ашиглана уу.')
            else:
                r1,r2,r3=st.columns(3)
                r1.metric('Дундаж хуримтлал',f'{rainfall.mean():.1f} мм')
                r2.metric('Хамгийн их хуримтлал',f'{rainfall.max():.1f} мм')
                r3.metric('Үндсэн индекст жин',f'{rain_weight}%')
                st.caption('Нийлбэр нь сонгосон хугацааных. Эх өгөгдлийн ~9–10 км нарийвчлал өөрчлөгдөхгүй.')
                st.json(metadata,expanded=False)
                st.markdown('**Сүүлийн 24 / 48 / 72 цагийн хуримтлал**')
                windows=st.columns(3)
                for box_,hrs in zip(windows,(24,48,72)):
                    window_file=Path(raw_dir)/f'rainfall_{hrs}h.tif'
                    if window_file.is_file():
                        import rasterio
                        with rasterio.open(window_file) as dataset:
                            values=dataset.read(1,masked=True)
                            box_.metric(f'{hrs} цаг',f'{float(values.mean()):.1f} мм')
                        box_.download_button(f'{hrs}ц GeoTIFF',window_file.read_bytes(),
                            file_name=window_file.name,mime='image/tiff')
                    else:
                        box_.caption(f'{hrs} цаг: тухайн хугацааны өгөгдөл хүрэлцэхгүй')
                pth=Path(raw_dir)/'rainfall_mm.tif'
                st.download_button('Rainfall GeoTIFF татах',pth.read_bytes(),file_name='rainfall_mm.tif',mime='image/tiff')
                st.download_button('Rainfall metadata татах',
                    (Path(raw_dir)/'rainfall_metadata.json').read_bytes(),file_name='rainfall_metadata.json',mime='application/json')
        except Exception as exc:
            st.error(f'Өгөгдөл унших/чанарын алдаа: {exc}')

with tab_data:
    st.subheader('Эх сурвалжийн шалгалт')
    st.dataframe(pd.DataFrame(source_status),hide_index=True,use_container_width=True)
    st.caption('SHP болон DEM файлууд энэ багцад ороогүй; Mac дээр татсан data/raw өгөгдлийг ашиглана.')
    st.subheader('Гаралтын өгөгдөл')
    if st.button('GeoTIFF / CSV / Provenance үүсгэх'):
        save_analysis_outputs(layers,grid,buildings,'outputs/pro')
        st.success('outputs/pro/ дотор risk_index.tif, building_risk.csv, provenance.json үүслээ.')
    for filename,mime in [('risk_index.tif','image/tiff'),('building_risk.csv','text/csv'),('provenance.json','application/json')]:
        target=Path('outputs/pro')/filename
        if target.exists():
            st.download_button(f'{filename} татах',target.read_bytes(),file_name=filename,mime=mime)
    st.download_button('Дүгнэлтийн JSON татах',json.dumps(summary,ensure_ascii=False,indent=2).encode('utf-8'),file_name='summary.json',mime='application/json')

with tab_methods:
    st.subheader('Weighted Overlay Analysis')
    st.latex(r'R = (1-w_P)(w_D D + w_E E + w_S S + w_L L) + w_P P')
    st.markdown("""**D:** голын ойр байдал; **E:** харьцангуй нам дор байдал; **S:** тэгш газрын proxy; **L:** газрын бүрхэвч (өгөгдөл байвал).
    
    - Голын ойр байдал: `exp(-distance_m / 500)`
    - Өндөршил: судалгааны бүсийн 10/90 перцентилд суурилсан нормчлол
    - Налуу: `1 - min(slope_deg / 25, 1)`
    - Ангилал: ≥0.62 өндөр, ≥0.40 дунд, бусад бага
    - Барилгын оноо: centroid дээрх ойрын grid нүдний индекс
    
    **P:** Сонгосон хугацааны хур тунадасны дундаж өдөр тутмын хуримтлалыг 30 мм/өдөр гэсэн туршилтын хуваариар 0–1-д оруулна.
    `w_P=0` бол үндсэн индекс өөрчлөгдөхгүй. `w_P>0` бол хэрэглэгчийн сонгосон хувилбарын шинжилгээ.

    **Нэмэлт:** OSM-д бүртгэлтэй ус зайлуулах суваг/шуудууг тусдаа давхаргаар харуулна. Жингийн өөрчлөлт нь бодит үерийн магадлал эсвэл гүнийг батлахгүй.

    **Хязгаарлалт:** Хөрсний нэвчилт, усны түвшин, түүхэн үерийн усанд авталтын баталгаажуулалт, гидравлик загвар ороогүй. Хотын ус зайлуулах шугамын нөлөө тооцоогүй. Маш эгц газрын уруйн үерийг дутуу үнэлж болно.""")
    st.json(summary)
