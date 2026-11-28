import io
import tempfile
import hashlib
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
import geopandas as gpd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
import rasterio
import engine as e

st.set_page_config(page_title='Hydro-Geodesy', page_icon='🌐', layout='wide')
st.markdown("""<style>
[data-testid="stAppViewContainer"]{background:#f1f5f9}
[data-testid="stHeader"]{background:#f1f5f9cc}
.block-container{max-width:1600px;padding:1.6rem 2.3rem 3rem}
[data-testid="stSidebar"]{background:#10283b;border-right:0}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding:1.25rem 1rem}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] span{color:#dbe8f2}
[data-testid="stSidebar"] .stButton button{justify-content:flex-start;background:#19374b;border:1px solid #29495e;color:#e5eff6;border-radius:7px;min-height:40px;padding:.4rem .8rem}
[data-testid="stSidebar"] .stButton button:hover{background:#24526a;border-color:#50c4bb}
[data-testid="stSidebar"] .stButton button[kind="primary"]{background:#087e89;border-color:#087e89}
[data-testid="stSidebar"] .stButton button:disabled{opacity:.42}
[data-testid="stSidebar"] hr{border-color:#355063}
[data-testid="stMetric"]{background:white;border:1px solid #dce5ed;border-radius:12px;padding:15px 18px;box-shadow:0 2px 6px #16334a08}
[data-testid="stMetricValue"]{font-weight:680;letter-spacing:-.04em;color:#17364b}
[data-testid="stMetricLabel"]{color:#526a7c}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"]{background:white;border:1px solid #e0e7ef;border-radius:10px;padding:8px}
h1,h2,h3{color:#17364b;letter-spacing:-.035em}
.sv-brand{font-size:23px;font-weight:800;letter-spacing:.04em;color:white;margin-bottom:3px}.sv-brand b{color:#50d1c1}.sv-brand-sub{color:#9cb7ca;font-size:10px;letter-spacing:.14em;margin-bottom:20px}
.sv-label{color:#8eacbf;font-size:10px;font-weight:700;letter-spacing:.13em;margin:12px 0 6px}
.sv-top{display:flex;justify-content:space-between;align-items:center;background:#10283b;color:white;padding:13px 20px;border-radius:10px;margin-bottom:18px;font-size:13px;gap:12px}.sv-top small{color:#9cb7ca}.sv-tag{background:#214858;color:#9ce3d8;border-radius:5px;padding:5px 10px;font-size:11px}
.sv-intro{background:linear-gradient(110deg,#14374c,#16505b);color:white;padding:24px;border-radius:12px;margin:6px 0 16px}.sv-intro h2{color:white;margin:0 0 6px;padding:0}.sv-intro p{color:#c6e2ea;margin:0;font-size:14px}
.sv-section{font-size:11px;color:#527183;font-weight:700;letter-spacing:.14em;margin:16px 0 8px}
.sv-empty{background:white;border:1px dashed #b6c8d4;border-radius:10px;padding:28px 20px;color:#526a7c;text-align:center;min-height:160px}.sv-empty strong{display:block;color:#17364b;font-size:16px;margin-bottom:9px}
</style>""", unsafe_allow_html=True)
S=st.session_state
pages=['01 · Study region', '02 · GRACE', '03 · Sentinel-2', '04 · GNSS', '05 · Integration', '06 · Interpretation', '07 · Scientific validation', '08 · Overview', '09 · Earth elastic loading']
if 'sv_page' not in S:
    S.sv_page=pages[7]
def navigate(target):
    S.sv_page=target
with st.sidebar:
    st.markdown('<div class="sv-brand"></b></div><div class="sv-brand-sub">HYDRO-GEODETIC INTELLIGENCE</div>', unsafe_allow_html=True)
    st.markdown('<div class="sv-label">DATASET CONFIGURATION</div>', unsafe_allow_html=True)
    S.include_s2=st.toggle('Include Sentinel-2', value=False, key='sv_optical')
    st.caption('GRACE + GNSS'+(' + Sentinel-2' if S.include_s2 else ''))
    st.markdown('<div class="sv-label">WORKSPACE</div>', unsafe_allow_html=True)
    for idx, label, icon in [(7, 'Overview', '▦'), (0, 'Study region', '⌖'), (1, 'GRACE water storage', '◉'), (3, 'GNSS network', '⌁'), (2, 'Sentinel-2', '▧'), (4, 'Data integration', '⇄'), (8, 'Earth elastic loading · ENU', '🌐'), (6, 'Elastic loading & validation', '∿'), (5, 'Research interpretation', '▤')]:
        st.button(f'{icon}   {label}', key=f'sv_nav_{idx}', use_container_width=True, type='primary' if S.sv_page==pages[idx] else 'secondary', on_click=navigate, args=(pages[idx],))
    st.markdown('<div class="sv-label">DATA READINESS</div>', unsafe_allow_html=True)
    for k, label in [('aoi', 'Study region'), ('grace', 'GRACE'), ('gnss', 'GNSS'), ('s2', 'Sentinel-2'), ('scientific_result', 'Validation')]:
        st.caption(('—  ' if k=='s2' and not S.include_s2 else '✓  ' if k in S else '○  ')+label)
    st.divider()
    st.caption('V6 interface · Python research engine')
page=S.sv_page
st.markdown('<div class="sv-top"><div><b>HYDRO-GEODETIC WORKSPACE</b> <small> / Research &amp; monitoring</small></div><span class="sv-tag">LOCAL WORKSPACE</span></div>', unsafe_allow_html=True)

def progress(label):
    p=st.progress(0, text=label)
    def cb(n, total):
        p.progress(min(n/total, 1.) if total else 0., text=f'{label} · {n:,} / {total:,}' if total else f'{label} · {n:,}')
    return p, cb

def map_region(aoi, stations=None):
    x0, y0, x1, y1=aoi.total_bounds
    m=folium.Map(tiles='OpenStreetMap', control_scale=True)
    folium.TileLayer('OpenStreetMap', name='Light basemap').add_to(m)
    folium.GeoJson(aoi.to_json(), name='Study region', style_function=lambda _: {'color':'#087c85', 'weight':2, 'fillOpacity':.12}).add_to(m)
    if stations is not None:
        for r in stations.itertuples():
            folium.CircleMarker([r.lat, r.lon], radius=4, tooltip=r.station, color='#b66b21', fill=True).add_to(m)
    m.fit_bounds([[y0, x0], [y1, x1]])
    folium.LayerControl().add_to(m)
    st_folium(m, height=470, use_container_width=True, returned_objects=[])

def csv(df, name):
    st.download_button('Export '+name+' CSV', df.to_csv(index=False).encode(), name+'.csv', 'text/csv')
def line(df, cols, x='month', title=''):
    df=df.copy()
    if x=='month' and len(df) and 'start' in S and 'end' in S:
        df[x]=pd.to_datetime(df[x])
        df=df.drop_duplicates(x).set_index(x).reindex(pd.date_range(pd.Timestamp(S.start).replace(day=1), S.end, freq='MS')).rename_axis(x).reset_index()
    fig=px.line(df, x=x, y=cols, markers=True, title=title, template='plotly_white')
    fig.update_traces(connectgaps=False)
    fig.update_layout(legend_title_text='Series', margin=dict(l=20, r=20, t=60, b=20))
    st.plotly_chart(fig, use_container_width=True)
def error(ex):
    st.error(f'{type(ex).__name__}: {ex}')
def set_region(aoi, start, end):
    aoi=aoi.to_crs(4326)
    aoi=aoi[aoi.geometry.notna()].copy()
    aoi.geometry=aoi.geometry.make_valid()
    if aoi.empty or not aoi.geom_type.isin(['Polygon', 'MultiPolygon']).all():
        raise ValueError('Upload polygon geometry.')
    if start>=end:
        raise ValueError('End date must be after start date.')
    key=hashlib.sha256(aoi.geometry.union_all().wkb+f'{start}/{end}'.encode()).hexdigest()[:12]
    if S.get('key')!=key:
        for k in ['grace', 'grace_grid', 'catalog', 's2', 's2maps', 'gnss', 'station_catalog', 'gnss_selected', 'scientific_result', 'network_screen', 'network_selected']:
            S.pop(k, None)
    S.update(aoi=aoi, start=start, end=end, key=key)

def need_region():
    if 'aoi' not in S:
        st.info('Complete Step 01 first.')
        st.stop()

def output_dir():
    p=e.ROOT/'outputs'/S.key
    p.mkdir(parents=True, exist_ok=True)
    return p

def joined():
    required=['grace', 'gnss']+(['s2'] if S.include_s2 else [])
    missing=[k for k in required if k not in S]
    if missing:
        st.info('Complete required data steps: '+', '.join(missing))
        st.stop()
    result=S.grace.merge(e.monthly_gnss(S.gnss), on='month', how='outer')
    if S.include_s2:
        result=result.merge(S.s2, on='month', how='outer')
    return result.sort_values('month')

def comparison(df):
    cols=['TWS_mm', 'GNSS_up_mm']
    v=df.copy()
    if S.include_s2:
        coverage=st.slider('Minimum Sentinel-2 valid fraction', 0., 1., .9, .05)
        optical=['NDVI', 'NDMI', 'MNDWI']
        cols+=optical
        v.loc[v.coverage.fillna(0)<coverage, optical]=np.nan
    return v, cols

def s2_tile(item):
    import re
    p=item.properties
    for key in ('s2:mgrs_tile', 'mgrs:tile'):
        val=str(p.get(key, '')).upper().lstrip('T')
        if re.fullmatch(r'[0-9]{2}[A-Z]{3}', val):
            return val
    if all(p.get(k) is not None for k in ('mgrs:utm_zone', 'mgrs:latitude_band', 'mgrs:grid_square')):
        val=f"{int(p['mgrs:utm_zone']):02d}{p['mgrs:latitude_band']}{p['mgrs:grid_square']}".upper()
        if re.fullmatch(r'[0-9]{2}[A-Z]{3}', val):
            return val
    m=re.search(r'(?:^|[_-])T?([0-9]{2}[A-Z]{3})(?=[_-]|$)', item.id.upper())
    if m:
        return m.group(1)
    raise ValueError(f'Cannot determine MGRS tile for {item.id}')

def s2_plan(items, per_tile):
    groups={}
    for item in items:
        key=(item.datetime.strftime('%Y-%m'), s2_tile(item))
        groups.setdefault(key, {})[item.id]=item
    plan={}
    rows=[]
    for (month, tile), unique in sorted(groups.items()):
        def rank(i):
            value=i.properties.get('eo:cloud_cover')
            return (float(value) if value is not None else 101., i.id)
        ordered=sorted(unique.values(), key=rank)
        selected=ordered[:int(per_tile)]
        plan.setdefault(month, []).extend(selected)
        rows.append({'month':month, 'tile':tile, 'available':len(ordered), 'selected':len(selected)})
    return plan, rows

st.title(page.split(' · ')[1])
st.caption('RESEARCH WORKSPACE  /  Satellite gravimetry · Optical Earth observation · GNSS')
if page==pages[0]:
    st.subheader('Define the common area and observation period')
    c, d=st.columns(2)
    start=c.date_input('Start date', value=S.get('start', date(2019, 1, 1)))
    end=d.date_input('End date', value=S.get('end', date(2025, 12, 31)))
    mode=st.radio('Boundary source', ['Rhine · HydroBASINS', 'Upload GeoJSON / GeoPackage / zipped shapefile'], horizontal=True)
    up=st.file_uploader('Study boundary', type=['geojson', 'json', 'gpkg', 'zip']) if mode.startswith('Upload') else None
    if st.button('Download / confirm study region', type='primary'):
        try:
            if mode.startswith('Rhine'):
                p, cb=progress('HydroBASINS download')
                a=e.rhine(cb)
                p.empty()
            else:
                if up is None:
                    raise ValueError('Choose a boundary file.')
                with tempfile.TemporaryDirectory() as t:
                    f=Path(t)/('boundary'+Path(up.name).suffix)
                    f.write_bytes(up.getvalue())
                    a=gpd.read_file(('zip://' if f.suffix=='.zip' else '')+str(f))
            set_region(a, start, end)
            S.aoi.to_file(output_dir()/'boundary.geojson', driver='GeoJSON')
        except Exception as ex: error(ex)
    if 'aoi' in S:
        a=S.aoi
        area=a.to_crs(3035).area.sum()/1e6
        c, d, f=st.columns(3)
        c.metric('Area', f'{area:,.0f} km²')
        d.metric('Start', str(S.start))
        f.metric('End', str(S.end))
        if area<200000:
            st.warning('Below CSR’s approximate 200,000 km² caution threshold. Treat basin EWH as exploratory.')
        st.info('Verify the downloaded drainage boundary visually before proceeding. Changing the confirmed region or dates clears dependent session results.')
        map_region(a)
        st.download_button('Export boundary', a.to_json(), 'study_region.geojson', 'application/geo+json')
elif page==pages[1]:
    need_region()
    st.subheader('CSR RL06.3 · corrected monthly Mascon')
    st.write('Downloads the full global NetCDF once. No repeated SLR, GIA or Gaussian corrections.')
    refresh=st.checkbox('Refresh cached global file')
    if st.button('Download / resume GRACE processing', type='primary'):
        try:
            p, cb=progress('Downloading GRACE bytes')
            f=e.download(e.CSR, e.DATA/'grace.nc', cb, refresh)
            p.empty()
            with st.spinner('Computing area-weighted basin anomalies…'): S.grace, S.grace_grid=e.grace(f, S.aoi, S.start, S.end)
            S.grace.to_csv(output_dir()/'grace.csv', index=False)
        except Exception as ex: error(ex)
    if 'grace' in S:
        df=S.grace
        c, d=st.columns(2)
        c.metric('Available months', len(df))
        d.metric('Mean anomaly', f'{df.TWS_mm.mean():.1f} mm')
        line(df, ['TWS_mm'], title='Terrestrial water storage · mm EWH')
        grid=S.grace_grid
        i=st.select_slider('Map observation', options=list(range(grid.sizes['time'])), format_func=lambda i:str(grid.time.values[i])[:10])
        z=grid.isel(time=i)
        limit=float(np.nanmax(np.abs(grid.values)))
        limit=max(limit, 1)
        fig=go.Figure(go.Heatmap(x=z.lon.values, y=z.lat.values, z=z.values, zmin=-limit, zmax=limit, colorscale='RdBu', colorbar={'title':'mm EWH'}))
        fig.update_yaxes(scaleanchor='x', scaleratio=1)
        st.plotly_chart(fig, use_container_width=True)
        st.caption('Quarter-degree display grid, not independent spatial resolution. Fractional basin mask with approximate area weighting; coastal leakage not separately corrected.')
        csv(df, 'grace')
elif page==pages[2]:
    need_region()
    st.subheader('Sentinel-2 · optional optical observations')
    if not S.include_s2:
        st.info('Sentinel-2 is disabled. Continue to GNSS, then Integration. Enable it in the sidebar whenever needed.')
        st.stop()
    c, d, f=st.columns(3)
    cloud=c.slider('Maximum scene cloud (%)', 10, 100, 70)
    res=d.selectbox('Analysis grid (m)', [1000, 2000, 500, 250], index=0)
    per_tile=f.number_input('Scenes per tile per month', 1, 30, 3)
    target=st.slider('Target valid basin coverage (%)', 50, 100, 90, 5)/100
    st.caption('Select the least cloudy scenes independently for every MGRS tile and month. Reads remote COG bands; no full SAFE downloads. Coverage target is a quality goal, not a guarantee.')
    sig=(S.key, int(cloud), int(res), int(per_tile))
    if S.get('s2_settings')!=sig:
        for key in ('s2', 's2maps'):
            S.pop(key, None)
        S.s2_settings=sig
    catalog_key=(S.key, int(cloud))
    if S.get('catalog_settings')!=catalog_key:
        S.pop('catalog', None)
    if st.button('Search imagery', type='secondary'):
        try:
            with st.spinner('Searching archive…'):
                S.catalog=e.sentinel_search(S.aoi, S.start, S.end, cloud)
                S.catalog_settings=catalog_key
            S.pop('s2', None)
            S.pop('s2maps', None)
        except Exception as ex: error(ex)
    if 'catalog' in S:
        try:
            items=S.catalog
            plan, detail=s2_plan(items, per_tile)
            c, d, f=st.columns(3)
            c.metric('Matching scenes', len(items))
            d.metric('Selected scenes', sum(map(len, plan.values())))
            f.metric('Distinct MGRS tiles', len({r['tile'] for r in detail}))
            if detail:
                st.dataframe(pd.DataFrame(detail).groupby('month', as_index=False).agg(tiles=('tile', 'nunique'), available=('available', 'sum'), selected=('selected', 'sum')), use_container_width=True)
                with st.expander('Tile selection details'):
                    st.dataframe(pd.DataFrame(detail), use_container_width=True)
            else:
                st.warning('No matching scenes. Try raising the scene cloud limit.')
            st.caption('Successful scenes are checkpointed. After restarting, confirm the same region, dates and settings, then search and resume. Changed scene sets may require new checkpoints.')
            if st.button('Download / resume Sentinel-2 processing', type='primary', disabled=not plan):
                rows=[]
                maps={}
                errors=[]
                out=output_dir()/f's2_tile_v2_{cloud}cloud_{res}m_{int(per_tile)}per_tile'
                out.mkdir(parents=True, exist_ok=True)
                for month, selected in sorted(plan.items()):
                    p, cb=progress(f'{month} · scene processing')
                    arr, inside, tr, fail=e.sentinel_month(selected, S.aoi, res, cb)
                    p.empty()
                    errors.extend(fail)
                    common=inside & np.isfinite(arr).all(axis=0)
                    coverage=float(common.sum()/max(1, inside.sum()))
                    vals=[float(x[common].mean()) if common.any() else np.nan for x in arr]
                    rows.append({'month':pd.Timestamp(month+'-01'), 'NDVI':vals[0], 'NDMI':vals[1], 'MNDWI':vals[2], 'coverage':coverage, 'scenes_used':len(selected)-len(fail), 'scenes_found':sum(r['available'] for r in detail if r['month']==month), 'tiles_selected':len({s2_tile(i) for i in selected})})
                    path=out/f's2_{month}_{res}m.tif'
                    tmp=path.with_suffix('.tmp.tif')
                    with rasterio.open(tmp, 'w', driver='GTiff', height=arr.shape[1], width=arr.shape[2], count=3, dtype='float32', crs='EPSG:3035', transform=tr, nodata=np.nan, compress='deflate') as dst:
                        dst.write(arr)
                        dst.descriptions=('NDVI', 'NDMI', 'MNDWI')
                    tmp.replace(path)
                    cov=out/f'coverage_{month}_{res}m.tif'
                    tmp=cov.with_suffix('.tmp.tif')
                    with rasterio.open(tmp, 'w', driver='GTiff', height=arr.shape[1], width=arr.shape[2], count=1, dtype='uint8', crs='EPSG:3035', transform=tr, nodata=255, compress='deflate') as dst:
                        dst.write(np.where(inside, common.astype('uint8'), 255).astype('uint8'), 1)
                        dst.set_band_description(1, 'Common valid index coverage (1=valid,0=missing)')
                    tmp.replace(cov)
                    maps[month]=(path, cov)
                    S.s2=pd.DataFrame(rows)
                    S.s2maps=maps
                    S.s2.to_csv(out/'sentinel2.csv', index=False)
                if errors:
                    st.warning(f'{len(errors)} scenes failed; rerun identical selection to retry.')
                    st.text('\n'.join(errors[:20]))
        except Exception as ex: error(ex)
    if 's2' in S:
        df=S.s2
        line(df, ['NDVI', 'NDMI', 'MNDWI'], title='Monthly indices · common valid pixels')
        st.plotly_chart(px.bar(df.assign(coverage_pct=df.coverage*100), x='month', y='coverage_pct', title='Valid basin coverage (%)').add_hline(y=target*100, line_dash='dash').update_yaxes(range=[0, 100]), use_container_width=True)
        st.dataframe(df.assign(coverage_pct=df.coverage*100), use_container_width=True)
        low=df[df.coverage<target]
        if not low.empty:
            st.warning(f'{len(low)} month(s) below coverage target. Increase scenes per tile or cloud limit; gaps may persist. Exclude low-coverage months from integration.')
        month=st.selectbox('Map month', list(S.s2maps))
        band=st.selectbox('Map layer', ['NDVI', 'NDMI', 'MNDWI', 'Coverage'])
        path, cov=S.s2maps[month]
        with rasterio.open(cov if band=='Coverage' else path) as src:
            z=src.read(1 if band=='Coverage' else ['NDVI', 'NDMI', 'MNDWI'].index(band)+1, masked=True).astype('float32').filled(np.nan)
            x=src.transform.c+(np.arange(src.width)+.5)*src.transform.a
            y=src.transform.f+(np.arange(src.height)+.5)*src.transform.e
        fig=go.Figure(go.Heatmap(x=x, y=y, z=z, zmin=0 if band=='Coverage' else -1, zmax=1, colorscale='RdYlGn', colorbar={'title':band}))
        fig.update_yaxes(scaleanchor='x')
        st.plotly_chart(fig, use_container_width=True)
        st.download_button('Export monthly indices GeoTIFF', path.read_bytes(), path.name, 'image/tiff')
        st.download_button('Export valid coverage GeoTIFF', cov.read_bytes(), cov.name, 'image/tiff')
        csv(df, 'sentinel2')
        st.warning('Coverage describes finite pixels after coarse-grid masking, not independently verified cloud-free coverage. No crop-only analysis or guaranteed full basin coverage.')
elif page==pages[3]:
    need_region()
    import network_ui
    network_ui.screen(S, output_dir(), progress, map_region)
    network_ui.plots(S)
elif page==pages[4]:
    need_region()
    df=joined()
    st.subheader('Common monthly observation table')
    st.dataframe(df, use_container_width=True)
    v, cols=comparison(df)
    z=v[['month']+cols].copy()
    z[cols]=(z[cols]-z[cols].mean())/z[cols].std()
    line(z.rename(columns={k:k.replace('_mm', '')+' (z)' for k in cols}), [k.replace('_mm', '')+' (z)' for k in cols], title='Standardized monthly observations (dimensionless z-scores)')
    st.caption('Missing months are not interpolated. Standardization is for visualization only.')
    corr=v[cols].corr(min_periods=6)
    fig=px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale='RdBu', text_auto='.2f', title='Exploratory Pearson correlation')
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(v[cols].notna().astype(int).T.dot(v[cols].notna().astype(int)), use_container_width=True)
    csv(df, 'integrated_monthly')
    df.to_csv(output_dir()/('integrated_all.csv' if S.include_s2 else 'integrated_grace_gnss.csv'), index=False)
elif page==pages[6]:
    need_region()
    import science_ui
    science_ui.render(S, output_dir(), progress, map_region)
elif page==pages[8]:
    import elastic_loading
    elastic_loading.render()
elif page==pages[7]:
    st.markdown('<div class="sv-intro"><h2>Regional monitoring &amp; analysis</h2><p>Satellite gravimetry · Permanent GNSS networks · Optional optical observations</p></div>', unsafe_allow_html=True)
    a, b, c, d=st.columns(4)
    a.metric('GRACE observations', len(S.grace) if 'grace' in S else '—')
    b.metric('GNSS stations', S.gnss.station.nunique() if 'gnss' in S else '—')
    c.metric('Optical months', len(S.s2) if S.include_s2 and 's2' in S else 'Off' if not S.include_s2 else '—')
    d.metric('Validation stations', len(S.scientific_result[1]) if 'scientific_result' in S else '—')
    st.markdown('<div class="sv-section">MONITORING NETWORK</div>', unsafe_allow_html=True)
    left, right=st.columns([2.2, 1], gap='medium')
    with left:
        with st.container(border=True):
            st.subheader('Study area & station map')
            if 'aoi' in S:
                st.caption(f'{S.start} — {S.end}')
                map_region(S.aoi, S.get('station_catalog'))
            else:
                st.markdown('<div class="sv-empty"><strong>No study area configured</strong>Confirm a basin boundary and observation period to display the live study map.</div>', unsafe_allow_html=True)
                st.button('Configure study region →', key='overview_region', type='primary', on_click=navigate, args=(pages[0],))
    with right:
        with st.container(border=True):
            st.subheader('Processing workflow')
            for k, label, idx in [('aoi', 'Study region', 0), ('grace', 'GRACE retrieval', 1), ('gnss', 'GNSS screening', 3), ('scientific_result', 'Elastic loading & validation', 6)]:
                st.caption(('COMPLETE' if k in S else 'NOT STARTED')+' · '+label)
                st.button('Open '+label, key='overview_'+k, use_container_width=True, on_click=navigate, args=(pages[idx],))
            if S.include_s2:
                st.button('Open optical analysis', key='overview_s2', use_container_width=True, on_click=navigate, args=(pages[2],))
    st.markdown('<div class="sv-section">OBSERVATION TIME SERIES</div>', unsafe_allow_html=True)
    a, b=st.columns(2)
    with a:
        with st.container(border=True):
            st.subheader('Water storage anomaly')
            if 'grace' in S:
                line(S.grace, ['TWS_mm'], title='Monthly equivalent water height (mm)')
            else:
                st.markdown('<div class="sv-empty"><strong>Awaiting GRACE data</strong>Monthly anomalies will appear after processing.</div>', unsafe_allow_html=True)
    with b:
        with st.container(border=True):
            st.subheader('Vertical ground motion')
            if 'gnss' in S:
                line(e.monthly_gnss(S.gnss), ['GNSS_up_mm'], title='Exploratory network median Up (mm)')
            else:
                st.markdown('<div class="sv-empty"><strong>Awaiting GNSS data</strong>Screen and select permanent stations to begin.</div>', unsafe_allow_html=True)
    st.caption('Observed data only. Exploratory correlations are not validated elastic loading predictions.')

else:
    need_region()
    df=joined()
    st.subheader('Evidence-based interpretation')
    st.caption('Rule-based observations, not AI-generated causal claims.')
    v, cols=comparison(df)
    lines=['Analysis mode: '+('GRACE + GNSS + Sentinel-2' if S.include_s2 else 'GRACE + GNSS (Sentinel-2 skipped).')]
    a=v.dropna(subset=['TWS_mm'])
    if not a.empty:
        low=a.loc[a.TWS_mm.idxmin()]
        high=a.loc[a.TWS_mm.idxmax()]
        lines.append(f'Lowest observed TWS anomaly: {low.TWS_mm:.1f} mm in {low.month:%Y-%m}; highest: {high.TWS_mm:.1f} mm in {high.month:%Y-%m}. These are anomalies relative to CSR’s baseline.')
    for col, label in [('GNSS_up_mm', 'GNSS Up')]+([('NDMI', 'Sentinel-2 NDMI'), ('NDVI', 'Sentinel-2 NDVI'), ('MNDWI', 'Sentinel-2 MNDWI')] if S.include_s2 else []):
        pair=v[['TWS_mm', col]].dropna()
        n=len(pair)
        r=pair.corr().iloc[0, 1] if n>=6 else np.nan
        lines.append(f'TWS versus {label}: r = {r:.2f}, {n} paired months.' if np.isfinite(r) else f'TWS versus {label}: insufficient paired or varying observations ({n} months).')
        if col=='GNSS_up_mm' and np.isfinite(r) and r<0:
            lines.append('Negative association is consistent with elastic loading, but does not establish that mechanism.')
    lines.append('Seasonality, atmospheric/ocean loading, station offsets and optical sampling may confound correlations. TWS is not groundwater alone; vegetation indices are not direct groundwater measurements. No causal attribution or validated elastic loading prediction is provided.')
    for t in lines:
        st.write(t)
    st.download_button('Export interpretation', '\n\n'.join(lines), 'interpretation.txt', 'text/plain')
