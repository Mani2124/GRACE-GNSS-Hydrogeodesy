"""GNSS availability screening and gap-aware display helpers."""
import numpy as np
import pandas as pd


def screen_records(d, station, start, end, sigma=10., min_days=20):
    start, end=pd.Timestamp(start), pd.Timestamp(end)
    all_days=pd.date_range(start, end, freq='D')
    d=d.copy()
    d['date']=pd.to_datetime(d.date).dt.normalize()
    d=d[d.date.between(start, end)].sort_values('sigma_mm').drop_duplicates('date')
    valid=d.raw_mm.notna() & d.sigma_mm.gt(0) & d.sigma_mm.le(sigma)
    present=d.set_index('date').raw_mm.reindex(all_days).notna()
    accepted=d.loc[valid].set_index('date').raw_mm.reindex(all_days).notna()
    m=pd.DataFrame({'present':present.astype(int), 'accepted':accepted.astype(int), 'expected':1}, index=all_days).resample('MS').sum()
    m['availability']=m.accepted/m.expected
    m['station']=station
    m.index.name='month'
    span=(d.date.max()-d.date.min()).days/365.2425 if len(d)>1 else 0.
    return dict(station=station, first=d.date.min(), last=d.date.max(), raw_fraction=float(present.mean()), accepted_fraction=float(accepted.mean()), missing_days=int((~present).sum()), usable_months=int((m.accepted>=min_days).sum()), span_years=span, median_sigma_mm=d.sigma_mm.median()), m.reset_index()


def gap_series(d, start, end, detrend=False):
    from scipy.optimize import least_squares
    cols=['East_mm', 'North_mm', 'Up_mm']
    d=d.copy()
    d['date']=pd.to_datetime(d.date).dt.normalize()
    d=d.drop_duplicates('date').set_index('date').reindex(pd.date_range(start, end, freq='D'))
    d.index.name='date'
    if detrend:
        t=(d.index-d.index[0]).days.to_numpy()/365.2425
        X=np.column_stack([np.ones(len(t)), t, np.sin(2*np.pi*t), np.cos(2*np.pi*t), np.sin(4*np.pi*t), np.cos(4*np.pi*t)])
        for col in cols:
            y=d[col].to_numpy(dtype=float)
            ok=np.isfinite(y)
            if ok.sum()<30 or np.ptp(t[ok])<1 or np.linalg.matrix_rank(X[ok])<6:
                d[col]=np.nan
                continue
            b=np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
            r=y[ok]-X[ok]@b
            scale=max(1., 1.4826*np.median(np.abs(r-np.median(r))))
            b=least_squares(lambda b:X[ok]@b-y[ok], b, loss='soft_l1', f_scale=scale).x
            d[col]=y-X[:, :2]@b[:2]
    return d.reset_index()
