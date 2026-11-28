import pandas as pd
import streamlit as st
import plotly.express as px
import science as q
import engine as e


def read_optional(file, columns, date=True):
    if file is None:
        return None
    d=pd.read_csv(file, dtype={'station':str})
    missing=set(columns)-set(d.columns)
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    d=d[columns].copy()
    d.station=d.station.str.upper().str.strip()
    d.date=pd.to_datetime(d.date, errors='raise').dt.normalize()
    for c in set(columns)-{'date', 'station'}:
        d[c]=pd.to_numeric(d[c], errors='raise')
    if d.isna().any().any() or d.duplicated(['station', 'date']).any():
        raise ValueError('Missing or duplicate correction records')
    return d


def render(S, out, progress, map_region):
    st.subheader('Station-level scientific validation · experimental')
    st.caption('2019–2025 recommended. No empirical scaling of GRACE predictions; independent load model comparison.')
    if 'station_catalog' not in S:
        st.info('Discover GNSS stations in Step 04 first.')
        return
    cat=S.station_catalog
    options=sorted(cat.station.unique())
    selected=st.multiselect('Candidate stations (up to 20 per run)', options, default=[c for c in S.get('network_selected', []) if c in options] or options[:min(8, len(options))], max_selections=20, key='validation_candidates_'+S.key+'_'+','.join(S.get('network_selected', [])))
    a, b, c=st.columns(3)
    sigma=a.number_input('Maximum daily Up uncertainty (mm)', 1., 50., 10.)
    days=b.slider('Minimum accepted days/month', 10, 28, 20)
    avail=c.slider('Minimum accepted daily fraction', .5, 1., .8, .05)
    st.caption('Eligibility also requires ≥5 years of span and ≥48 usable months. Candidate selection is not a quality ranking until the data have been checked.')
    st.markdown('**Optional independently sourced corrections**')
    off=st.file_uploader('Documented vertical offsets CSV (station,date,step_mm)', type='csv', key='valoff')
    load=st.file_uploader('Daily atmospheric and ocean displacement CSV (station,date,atm_mm,ocean_mm)', type='csv', key='valload')
    st.caption('Positive is Up. Offset steps are subtracted from event date onward. Loading corrections are subtracted only for matched days; do not supply corrections already applied to GNSS or represented in the GRACE target. Confirm provenance, frame and sign.')
    confirmed=st.checkbox('I verified the provenance, sign, reference frame and no double correction', value=False) if off or load else False
    if not off or not load:
        st.warning('Missing correction inputs: results remain exploratory. Automatic offset metadata and atmospheric/ocean retrieval are not implemented.')
    lmax=st.selectbox('Maximum loading degree (sensitivity test)', [30, 60, 90, 120], index=1)
    refresh=st.checkbox('Refresh cached GNSS station files', value=False, key='valrefresh')
    if st.button('Download / resume GNSS and run validation', type='primary', disabled=not selected):
        S.pop('scientific_result', None)
        try:
            if (off or load) and not confirmed:
                raise ValueError('Confirm correction provenance first')
            offsets=read_optional(off, ['station', 'date', 'step_mm'])
            loads=read_optional(load, ['station', 'date', 'atm_mm', 'ocean_mm'])
            path=e.DATA/'grace.nc'
            if not path.exists():
                raise ValueError('Download GRACE in Step 02 first')
            parts=[]
            failures=[]
            p, cb=progress('GNSS stations')
            for i, code in enumerate(selected):
                try:
                    f=e.download(e.NGL+f'tenv3/IGS20/{code}.tenv3', e.DATA/'gnss'/f'{code}.tenv3', refresh=refresh)
                    d=q.prepare_daily(f, code, S.start, S.end)
                    if d.empty:
                        raise ValueError('No daily records')
                    parts.append(d)
                except Exception as exc: failures.append(f'{code}: {exc}')
                cb(i+1, len(selected))
            p.empty()
            if failures:
                st.warning('\n'.join(failures))
            if not parts:
                raise ValueError('No candidate GNSS data')
            qc, monthly, detail=q.quality(pd.concat(parts, ignore_index=True), S.start, S.end, sigma, days, avail, offsets, loads)
            out=out/'scientific_validation'
            out.mkdir(exist_ok=True, parents=True)
            qc.to_csv(out/'station_quality.csv', index=False)
            detail.to_csv(out/'daily_quality.csv', index=False)
            monthly.to_csv(out/'monthly_gnss.csv', index=False)
            st.dataframe(qc, use_container_width=True)
            if monthly.empty:
                raise ValueError('No eligible station; inspect station_quality.csv or return to GNSS screening and choose long-running stations. No loading calculation was run.')
            chosen=cat[cat.station.isin(monthly.station.unique())].drop_duplicates('station')
            p, cb=progress('Global elastic loading prediction')
            pred=q.predict(path, chosen, S.start, S.end, lmax, cb)
            p.empty()
            metrics, pairs=q.validate(monthly, pred)
            pred.to_csv(out/'predicted_up.csv', index=False)
            metrics.to_csv(out/'validation_metrics.csv', index=False)
            pairs.to_csv(out/'paired_displacement.csv', index=False)
            import json
            info=dict(start=str(S.start), end=str(S.end), lmax=lmax, frame='CM', love_model='PREM 0', offset_file=off.name if off else None, loading_file=load.name if load else None, minimum_availability=avail, minimum_days=days, max_sigma_mm=sigma, failed_stations=failures, method='Independent model, in-period separate linear detrending with annual/semiannual terms retained; not holdout validation')
            (out/'method.json').write_text(json.dumps(info, indent=2), encoding='utf8')
            S.scientific_result=(qc, metrics, pairs, chosen, info)
        except Exception as exc: st.error(f'{type(exc).__name__}: {exc}')
    if 'scientific_result' in S:
        qc, metrics, pairs, chosen, info=S.scientific_result
        st.subheader('Quality ranking')
        st.dataframe(qc, use_container_width=True)
        map_region(S.aoi, chosen)
        st.subheader('Station validation metrics')
        st.dataframe(metrics, use_container_width=True)
        code=st.selectbox('Validation station', metrics.station.tolist())
        d=pairs[pairs.station==code]
        st.plotly_chart(px.line(d, x='month', y=['observed_mm_detrended', 'predicted_mm_detrended'], markers=True, labels={'value':'Vertical displacement (mm)'}, title='Observed vs independent GRACE prediction · detrended'), use_container_width=True)
        st.plotly_chart(px.line(d, x='month', y='residual_mm', markers=True, title='Observed minus predicted (mm)'), use_container_width=True)
        st.plotly_chart(px.scatter(d, x='predicted_mm_detrended', y='observed_mm_detrended', hover_data=['month'], title='Matched months (mm)'), use_container_width=True)
        for name, df in [('station_quality', qc), ('validation_metrics', metrics), ('paired_displacement', pairs)]:
            st.download_button('Export '+name, df.to_csv(index=False), name+'.csv', 'text/csv')
        st.write('Interpretation: positive correlation indicates agreement in temporal variability; RMSE and MAE measure amplitude mismatch after detrending. Seasonal phase is observed minus predicted peak timing. These are in-period descriptive comparisons, not independent confirmation of a causal mechanism.')
        st.warning('Global CSR mass field includes ocean mass and product-specific corrections. This is a band-limited spherical elastic model, not a validated hydrology-only solution. Reference-frame consistency, degree zero, ocean/atmospheric treatment and independent benchmark tests must be checked. Missing correction files are not silently assumed zero in a claimed corrected result.')
        st.json(info)
