from pathlib import Path
import io
import numpy as np
import pandas as pd
import geopandas as gpd
import requests
import xarray as xr
from shapely.geometry import Point, mapping
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
import rasterio
from pystac_client import Client

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
DATA.mkdir(exist_ok=True)
CSR='https://download.csr.utexas.edu/outgoing/grace/RL0603_mascons/CSR_GRACE_GRACE-FO_RL0603_Mascons_all-corrections.nc'
HYDRO='https://data.hydrosheds.org/file/hydrobasins/standard/hybas_eu_lev06_v1c.zip'
NGL='https://geodesy.unr.edu/gps_timeseries/IGS20/'

def download(url, path, progress=lambda *x:None, refresh=False):
    import json, re
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not refresh:
        return path
    tmp = path.with_suffix(path.suffix + '.part')
    meta = tmp.with_suffix(tmp.suffix + '.json')
    try:
        old = json.loads(meta.read_text())
    except (OSError, ValueError):
        old = {}
    n = tmp.stat().st_size if tmp.exists() else 0
    validator = old.get('validator')
    resume = bool(n and old.get('url') == url and validator)
    headers = {'Accept-Encoding': 'identity'}
    if resume:
        headers.update({'Range': f'bytes={n}-', 'If-Range': validator})
    with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as r:
        if r.status_code == 416 and resume:
            r.close()
            tmp.unlink(missing_ok=True)
            meta.unlink(missing_ok=True)
            return download(url, path, progress, refresh)
        r.raise_for_status()
        if r.headers.get('Content-Encoding', 'identity').lower() != 'identity':
            raise IOError('Unexpected compressed HTTP response; cannot safely resume')
        if r.status_code == 206:
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range', ''))
            if not resume or not match or int(match[1]) != n or int(match[2])+1 != int(match[3]):
                raise IOError('Unexpected partial response; refusing to append')
            total = int(match[3])
            mode = 'ab'
        elif r.status_code == 200:
            n = 0
            mode = 'wb'
            total = int(r.headers.get('Content-Length', 0))
        else:
            raise IOError(f'Unexpected HTTP status {r.status_code}')
        etag = r.headers.get('ETag', '')
        token = etag if etag and not etag.startswith('W/') else r.headers.get('Last-Modified')
        with tmp.open(mode) as f:
            meta.write_text(json.dumps({'url':url, 'validator':token or (validator if mode=='ab' else None)}))
            progress(n, total)
            for chunk in r.iter_content(1024*1024):
                if chunk:
                    f.write(chunk)
                    n += len(chunk)
                    progress(n, total)
        if total and n != total:
            raise IOError('Incomplete download; partial file retained')
    tmp.replace(path)
    meta.unlink(missing_ok=True)
    return path


def rhine(progress):
    p=download(HYDRO, DATA/'hydrobasins.zip', progress)
    g=gpd.read_file('zip://'+str(p)).to_crs(4326)
    # Select connected main basin through a point on the Rhine near Bonn.
    point=Point(7.112, 50.736)
    hit=g[g.geometry.covers(point)]
    if hit.empty:
        raise ValueError('Rhine seed not inside HydroBASINS; upload verified boundary.')
    basin=g[g.MAIN_BAS==hit.iloc[0].MAIN_BAS].geometry.union_all()
    out=gpd.GeoDataFrame({'name':['Rhine drainage system (verify boundary)']}, geometry=[basin], crs=4326)
    area=out.to_crs(3035).area.iloc[0]/1e6
    if not 130000<area<230000:
        raise ValueError(f'Unexpected Rhine area {area:,.0f} km²; upload verified basin.')
    return out

def grace(path, aoi, start, end):
    with xr.open_dataset(path, decode_cf=False) as raw:
        for var in raw.variables:
            attrs = raw[var].attrs
            if 'Units' in attrs and 'units' not in attrs:
                attrs['units'] = attrs.pop('Units')
        ds = xr.decode_cf(raw).sortby('time')
        rename={k:v for k, v in [('latitude', 'lat'), ('longitude', 'lon')] if k in ds.dims}
        ds=ds.rename(rename)
        candidates=[k for k, v in ds.data_vars.items() if {'time', 'lat', 'lon'}.issubset(v.dims)]
        name=next((k for k in ['lwe_thickness', 'ewh', 'lwe'] if k in candidates), None)
        if name is None:
            raise ValueError(f'Cannot identify EWH variable: {candidates}')
        v=ds[name]
        units=str(v.attrs.get('units') or v.attrs.get('unit') or '').lower().strip()
        if units.startswith(('cm', 'centimeter', 'centimetre')):
            factor=10
        elif units.startswith(('mm', 'millimeter', 'millimetre')):
            factor=1
        elif units in ('m', 'meter', 'metre', 'meters', 'metres') or units.startswith('m '):
            factor=1000
        else:
            raise ValueError(f'Unrecognized EWH units: {units!r}; attributes: {v.attrs}')
        v=v.assign_coords(lon=(v.lon+180)%360-180).sortby('lon').sortby('lat', ascending=False)
        x0, y0, x1, y1=aoi.total_bounds
        v=v.sel(lon=slice(x0-.25, x1+.25), lat=slice(y1+.25, y0-.25), time=slice(str(start), str(end))).transpose('time', 'lat', 'lon').load()*factor
    if not v.sizes['time']:
        raise ValueError('No GRACE observations in period; check selected dates against the CSR file coverage.')
    v.attrs['units']='mm'
    dx=abs(float(v.lon[1]-v.lon[0]))
    dy=abs(float(v.lat[1]-v.lat[0]))
    transform=from_origin(float(v.lon[0])-dx/2, float(v.lat[0])+dy/2, dx, dy)
    # Fractional coverage by 8x supersampling, cosine-latitude area weights.
    from affine import Affine
    h, w=v.sizes['lat'], v.sizes['lon']
    s=8
    mask=geometry_mask([mapping(aoi.geometry.union_all())], out_shape=(h*s, w*s), transform=transform*Affine.scale(1/s), invert=True).reshape(h, s, w, s).mean(axis=(1, 3))
    weights=xr.DataArray(mask*np.cos(np.deg2rad(v.lat.values))[:, None], dims=['lat', 'lon'], coords={'lat':v.lat, 'lon':v.lon})
    mean=v.weighted(weights).mean(('lat', 'lon'))
    series=pd.DataFrame({'month':pd.to_datetime(v.time.values).to_period('M').to_timestamp(), 'TWS_mm':mean.values}).groupby('month', as_index=False).mean()
    return series, v.where(weights>0)

def stations(aoi):
    p=download(NGL+'llh/llh.out', DATA/'stations.txt')
    df=pd.read_csv(p, sep=r'\s+', header=None, names=['station', 'lat', 'lon', 'height'])
    df['lon']=(df.lon+180)%360-180
    g=gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs=4326)
    return pd.DataFrame(g[g.geometry.within(aoi.geometry.union_all())].drop(columns='geometry')).reset_index(drop=True)

def gnss_one(code, start, end):
    p=download(NGL+f'tenv3/IGS20/{code}.tenv3', DATA/'gnss'/f'{code}.tenv3')
    d=pd.read_csv(p, sep=r'\s+')
    d.columns=d.columns.str.strip()
    # NGL tenv3 columns: integer metres and fractional metres, combined before centering.
    dates=pd.to_datetime(d.iloc[:, 1], format='%y%b%d', errors='coerce')
    out=pd.DataFrame({'date':dates})
    for label, i, j in [('East_mm', 7, 8), ('North_mm', 9, 10), ('Up_mm', 11, 12)]:
        out[label]=(pd.to_numeric(d.iloc[:, i], errors='coerce')+pd.to_numeric(d.iloc[:, j], errors='coerce'))*1000
    out=out[(out.date>=pd.Timestamp(start))&(out.date<=pd.Timestamp(end))].dropna().sort_values('date')
    if out.empty:
        raise ValueError('No observations in selected dates')
    for c in ['East_mm', 'North_mm', 'Up_mm']:
        out[c]-=out[c].median()
    out['station']=code
    return out

def monthly_gnss(d):
    d=d.copy()
    d['month']=d.date.dt.to_period('M').dt.to_timestamp()
    g=d.groupby(['station', 'month']).Up_mm.agg(['median', 'count']).reset_index()
    g=g[g['count']>=10]
    return g.groupby('month').agg(GNSS_up_mm=('median', 'median'), stations=('station', 'nunique')).reset_index()

def sentinel_search(aoi, start, end, cloud):
    cat=Client.open('https://earth-search.aws.element84.com/v1')
    return list(cat.search(collections=['sentinel-2-l2a'], intersects=mapping(aoi.geometry.union_all()), datetime=f'{start}/{end}', query={'eo:cloud_cover':{'lt':cloud}}).items())

def sentinel_month(items, aoi, res, progress):
    bounds=aoi.to_crs(3035).total_bounds
    x0, y0, x1, y1=bounds
    w=int(np.ceil((x1-x0)/res))
    h=int(np.ceil((y1-y0)/res))
    tr=from_origin(x0, y1, res, res)
    if w*h>2_000_000:
        raise ValueError('Choose coarser resolution for this region')
    inside=geometry_mask([mapping(aoi.to_crs(3035).geometry.union_all())], out_shape=(h, w), transform=tr, invert=True)
    sums=np.zeros((3, h, w), np.float32)
    counts=np.zeros((3, h, w), np.uint16)
    failures=[]
    # Cache the accumulated successful scenes, scoped to exact inputs.
    import hashlib, json
    spec = {'version':2, 'geometry':aoi.to_crs(4326).geometry.union_all().wkb_hex,
            'resolution':int(res), 'items':sorted(item.id for item in items),
            'shape':[h, w], 'transform':list(tr)}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    folder = DATA/'s2_checkpoints'
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder/(key+'.npz')
    completed = set()
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            sums = saved['sums']
            counts = saved['counts']
            completed = set(saved['completed'].tolist())
    progress(len(completed), len(items))
    for i, item in enumerate(items):
        if item.id in completed:
            continue
        try:
            vals={}
            for key in ['red', 'green', 'nir', 'swir16', 'scl']:
                asset=item.assets[key]
                with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_TIMEOUT='60'):
                    with rasterio.open(asset.href) as src, WarpedVRT(src, crs='EPSG:3035', transform=tr, width=w, height=h, resampling=Resampling.nearest if key=='scl' else Resampling.average) as vrt:
                        arr=vrt.read(1, masked=True).astype('float32').filled(np.nan)
                if key!='scl':
                    band=asset.extra_fields.get('raster:bands', [{}])[0]
                    scale=band.get('scale', .0001)
                    offset=band.get('offset', 0)
                    if item.properties.get('earthsearch:boa_offset_applied') is True:
                        offset=0
                    arr=arr*scale+offset
                vals[key]=arr
        except Exception as e:
            failures.append(f'{item.id}: {e}')
            continue
        clear=inside & np.isin(vals['scl'], [4, 5, 6])
        for j, (a, b) in enumerate([('nir', 'red'), ('nir', 'swir16'), ('green', 'swir16')]):
            aa, bb=vals[a], vals[b]
            den=aa+bb
            good=clear & np.isfinite(aa)&np.isfinite(bb)&(aa>=0)&(bb>=0)&(den>1e-6)
            z=np.divide(aa-bb, den, out=np.zeros_like(aa), where=good)
            sums[j][good]+=z[good]
            counts[j][good]+=1
        completed.add(item.id)
        tmp_checkpoint = checkpoint.with_suffix('.tmp')
        with tmp_checkpoint.open('wb') as handle:
            np.savez_compressed(handle, sums=sums, counts=counts,
                                completed=np.array(sorted(completed), dtype=str))
        tmp_checkpoint.replace(checkpoint)
        progress(len(completed), len(items))
    result=np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts>0)
    return result, inside, tr, failures

def merge(grace_df, s2_df, gnss_df):
    return grace_df.merge(s2_df, on='month', how='outer').merge(gnss_df, on='month', how='outer').sort_values('month')
