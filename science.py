"""Experimental regional hydrogeodesy: explicit corrections, QC, global loading."""
import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import least_squares
from numpy.polynomial.legendre import legval


def prepare_daily(path, code, start, end):
    d=pd.read_csv(path, sep=r'\s+')
    if len(d.columns)<17 or 'sig_u(m)' not in d.columns:
        raise ValueError('Unexpected NGL tenv3 header')
    out=pd.DataFrame({'date':pd.to_datetime(d.iloc[:, 1], format='%y%b%d', errors='coerce'), 'raw_mm':1000*(pd.to_numeric(d.iloc[:, 11], errors='coerce')+pd.to_numeric(d.iloc[:, 12], errors='coerce')), 'sigma_mm':1000*pd.to_numeric(d['sig_u(m)'], errors='coerce')})
    out=out.dropna().sort_values('sigma_mm').drop_duplicates('date').sort_values('date')
    out=out[out.date.between(pd.Timestamp(start), pd.Timestamp(end))].copy()
    out['station']=code
    if not out.empty:
        out.raw_mm-=out.raw_mm.median()
    return out


def design(t):
    return np.column_stack([np.ones(len(t)), t, np.cos(2*np.pi*t), np.sin(2*np.pi*t), np.cos(4*np.pi*t), np.sin(4*np.pi*t)])


def robust_fit(X, y):
    b=np.linalg.lstsq(X, y, rcond=None)[0]
    r=y-X@b
    scale=max(1., 1.4826*np.median(np.abs(r-np.median(r))))
    return least_squares(lambda b:X@b-y, b, loss='soft_l1', f_scale=scale).x


def quality(daily, start, end, max_sigma=10, min_days=20, min_availability=.8, offsets=None, loads=None):
    rows=[]
    series=[]
    detail=[]
    for code, d in daily.groupby('station'):
        d=d.copy().sort_values('date')
        d['corrected_mm']=d.raw_mm
        d['offset_mm']=0.
        d['loading_mm']=0.
        if offsets is not None:
            for r in offsets[offsets.station==code].itertuples():
                d.loc[d.date>=r.date, 'offset_mm']+=r.step_mm
        d.corrected_mm-=d.offset_mm
        if loads is not None:
            d=d.drop(columns='loading_mm').merge(loads[loads.station==code][['date', 'atm_mm', 'ocean_mm']], on='date', how='left', validate='one_to_one')
            d['loading_mm']=d.atm_mm+d.ocean_mm
            d.corrected_mm-=d.loading_mm
        good=d.sigma_mm.gt(0)&d.sigma_mm.le(max_sigma)&np.isfinite(d.corrected_mm)
        t=(d.date-pd.Timestamp('2000-01-01')).dt.days.to_numpy()/365.2425
        if good.sum()>=30:
            X=design(t)
            b=robust_fit(X[good], d.corrected_mm.to_numpy()[good])
            r=d.corrected_mm-X@b
            med=r[good].median()
            mad=max(1., 1.4826*np.median(np.abs(r[good]-med)))
            good &= (r-med).abs()<=5*mad
        d['accepted']=good
        detail.append(d)
        n=int(good.sum())
        availability=n/((pd.Timestamp(end)-pd.Timestamp(start)).days+1)
        m=d[good].assign(month=lambda x:x.date.dt.to_period('M').dt.to_timestamp()).groupby('month').agg(observed_mm=('corrected_mm', 'median'), raw_mm=('raw_mm', 'median'), days=('date', 'size')).reset_index()
        m=m[m.days>=min_days].copy()
        m['station']=code
        span=(d.date.max()-d.date.min()).days/365.2425 if len(d) else 0
        eligible=availability>=min_availability and span>=5 and len(m)>=48
        rows.append(dict(station=code, availability=availability, accepted_days=n, span_years=span, usable_months=len(m), eligible=eligible, median_sigma_mm=d.sigma_mm.median()))
        if eligible:
            series.append(m)
    return pd.DataFrame(rows).sort_values(['eligible', 'availability'], ascending=False), pd.concat(series, ignore_index=True) if series else pd.DataFrame(columns=['station', 'month', 'observed_mm', 'raw_mm', 'days']), pd.concat(detail, ignore_index=True)


def cell_area(lat, lon):
    lat=np.asarray(lat, dtype=float)
    lon=np.asarray(lon, dtype=float)
    dy=abs(np.diff(lat)).mean()
    dx=abs(np.diff(lon)).mean()
    if not np.allclose(abs(np.diff(lat)), dy, atol=1e-5) or not np.allclose(abs(np.diff(lon)), dx, atol=1e-5) or not np.isclose(dx*len(lon), 360) or not np.isclose(dy*len(lat), 180):
        raise ValueError('Expected regular global cell-center grid')
    return np.deg2rad(dx)*(np.sin(np.deg2rad(np.clip(lat+dy/2, -90, 90)))-np.sin(np.deg2rad(np.clip(lat-dy/2, -90, 90))))[:, None]


def kernel(lat, lon, station_lat, station_lon, hl):
    # Addition theorem: sum h_l P_l(cos psi) * dOmega / 4pi * 3 rho_w/rho_earth.
    # Degree zero omitted (global mean mass convention); no extra Gaussian filter.
    phi=np.deg2rad(np.asarray(lat, dtype=float))[:, None]
    lam=np.deg2rad(np.asarray(lon, dtype=float)-station_lon)[None, :]
    p=np.deg2rad(station_lat)
    x=np.clip(np.sin(phi)*np.sin(p)+np.cos(phi)*np.cos(p)*np.cos(lam), -1, 1)
    h=np.array(hl, dtype=float)
    h[0]=0
    return (3*1000/5517)/(4*np.pi)*legval(x, h)*cell_area(lat, lon)


def predict(path, stations, start, end, lmax=60, progress=lambda *args:None):
    from gravity_toolkit.read_love_numbers import load_love_numbers
    hl, _, _=load_love_numbers(lmax, LOVE_NUMBERS=0, REFERENCE='CM', FORMAT='tuple')
    with xr.open_dataset(path, decode_cf=False) as raw:
        for var in raw.variables:
            a=raw[var].attrs
            if 'Units' in a and 'units' not in a:
                a['units']=a.pop('Units')
        ds=xr.decode_cf(raw).sortby('time')
        ds=ds.rename({k:v for k, v in [('latitude', 'lat'), ('longitude', 'lon')] if k in ds.dims})
        v=ds.lwe_thickness.sel(time=slice(str(start), str(end))).transpose('time', 'lat', 'lon')
        units=str(v.attrs.get('units', '')).lower().strip()
        factor=10 if units.startswith(('cm', 'centimeter', 'centimetre')) else 1 if units.startswith(('mm', 'millimeter', 'millimetre')) else 1000 if units in ('m', 'meter', 'meters', 'metre', 'metres') else None
        if factor is None:
            raise ValueError(f'Unknown EWH units: {units}')
        if not v.sizes['time']:
            raise ValueError('No GRACE observations')
        # Kernels evaluated on native global grid, not basin-clipped grid.
        ks=np.stack([kernel(v.lat.values, v.lon.values, r.lat, r.lon, hl).ravel() for r in stations.itertuples()])
        result=[]
        for i in range(v.sizes['time']):
            a=np.asarray(v.isel(time=i).values, dtype=float).ravel()*factor
            if not np.isfinite(a).all():
                raise ValueError('Missing global mass cells; cannot silently zero fill')
            u=ks@a
            month=pd.Timestamp(v.time.values[i]).to_period('M').to_timestamp()
            result.extend(dict(station=s, month=month, predicted_mm=x) for s, x in zip(stations.station, u))
            progress(i+1, v.sizes['time'])
    return pd.DataFrame(result).groupby(['station', 'month'], as_index=False).predicted_mm.mean()


def validate(monthly, pred):
    paired=monthly.merge(pred, on=['station', 'month'], validate='one_to_one')
    rows=[]
    frames=[]
    for code, d in paired.groupby('station'):
        d=d.sort_values('month').copy()
        t=(d.month-pd.Timestamp('2000-01-01')).dt.days.to_numpy()/365.2425
        X=design(t)
        if len(d)<24 or np.linalg.matrix_rank(X)<6:
            continue
        # Fit and remove only intercept and trend; preserve fitted seasonal signals.
        phases={}
        amps={}
        for col in ('observed_mm', 'predicted_mm'):
            y=d[col].to_numpy()
            b=np.linalg.lstsq(X, y, rcond=None)[0]
            d[col+'_detrended']=y-X[:, :2]@b[:2]
            amps[col]=np.hypot(b[2], b[3])
            phases[col]=(np.arctan2(b[3], b[2])/(2*np.pi)*365.2425)%365.2425
        a=d.observed_mm_detrended
        b=d.predicted_mm_detrended
        d['residual_mm']=a-b
        rows.append(dict(station=code, n=len(d), correlation=a.corr(b), RMSE_mm=np.sqrt(np.mean((a-b)**2)), MAE_mm=np.mean(abs(a-b)), observed_annual_mm=amps['observed_mm'], predicted_annual_mm=amps['predicted_mm'], phase_difference_days=(phases['observed_mm']-phases['predicted_mm']+182.62125)%365.2425-182.62125))
        frames.append(d)
    if not frames:
        raise ValueError('No station has at least 24 paired months')
    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True)
