import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import engine as e
import science as q
from network import screen_records, gap_series


def screen(S, out, progress, map_region):
    st.subheader('GNSS network · availability screening')
    st.caption('Screen downloaded daily records before choosing stations. Formal uncertainty screening is preliminary; offsets and robust residual QC occur in scientific validation.')
    if st.button('Discover stations inside region'):
        try:
            S.station_catalog=e.stations(S.aoi)
        except Exception as exc: st.error(str(exc))
    if 'station_catalog' not in S:
        return
    cat=S.station_catalog
    st.metric('Catalog stations', len(cat))
    map_region(S.aoi, cat)
    options=sorted(cat.station.unique())
    chosen=st.multiselect('Candidates to screen (all selected by default)', options, default=options, key='screen_candidates_'+S.key)
    a, b, c=st.columns(3)
    sigma=a.number_input('Max formal Up uncertainty (mm)', 1., 50., 10., key='screen_sigma')
    days=b.slider('Min valid days per month', 10, 28, 20, key='screen_days')
    fraction=c.slider('Min valid daily fraction', .5, 1., .8, .05, key='screen_fraction')
    refresh=st.checkbox('Refresh cached station files (if old or incomplete)', key='screen_refresh')
    folder=out/'network'
    folder.mkdir(parents=True, exist_ok=True)
    if st.button('Download / resume & screen stations', type='primary', disabled=not chosen):
        rows=[]
        monthly=[]
        errors=[]
        p, cb=progress('Screening station files')
        for i, code in enumerate(chosen):
            try:
                f=e.download(e.NGL+f'tenv3/IGS20/{code}.tenv3', e.DATA/'gnss'/f'{code}.tenv3', refresh=refresh)
                d=q.prepare_daily(f, code, S.start, S.end)
                row, m=screen_records(d, code, S.start, S.end, sigma, days)
                rows.append(row)
                monthly.append(m)
            except Exception as exc: errors.append({'station':code, 'error':str(exc)})
            cb(i+1, len(chosen))
        p.empty()
        if errors:
            st.warning(f'{len(errors)} station files failed')
            st.dataframe(pd.DataFrame(errors))
            pd.DataFrame(errors).to_csv(folder/'screen_errors.csv', index=False)
        if rows:
            S.network_screen=(pd.DataFrame(rows), pd.concat(monthly, ignore_index=True), float(sigma), int(days))
            S.pop('network_selected', None)
            S.pop('screen_selection_'+S.key, None)
        else:
            st.error('No station records could be screened.')
            return
    if 'network_screen' not in S:
        return
    rank, m, used_sigma, used_days=S.network_screen
    rank=rank.copy()
    rank['eligible_preliminary']=(rank.accepted_fraction>=fraction)&(rank.span_years>=5)&(rank.usable_months>=48)
    rank=rank.sort_values(['eligible_preliminary', 'accepted_fraction', 'usable_months'], ascending=False)
    rank.to_csv(folder/'station_availability.csv', index=False)
    m.to_csv(folder/'monthly_availability.csv', index=False)
    st.caption(f'Screened using sigma ≤ {used_sigma:g} mm and ≥ {used_days} accepted days/month. Rerun screening if those two settings change.')
    a, b, c=st.columns(3)
    a.metric('Screened stations', len(rank))
    b.metric('Preliminary eligible', int(rank.eligible_preliminary.sum()))
    c.metric('Best daily availability', f'{rank.accepted_fraction.max():.1%}')
    st.dataframe(rank, use_container_width=True, column_config={'raw_fraction':st.column_config.NumberColumn('Raw daily fraction', format='%.3f'), 'accepted_fraction':st.column_config.NumberColumn('Accepted daily fraction', format='%.3f')})
    for measure, label in [('availability', 'Accepted daily fraction'), ('present', 'Raw observation days')]:
        pivot=m.pivot(index='station', columns='month', values=measure).reindex(rank.station)
        fig=go.Figure(go.Heatmap(z=pivot.values, x=pivot.columns, y=pivot.index, zmin=0, zmax=1 if measure=='availability' else 31, colorscale='Viridis', colorbar={'title':label}, hovertemplate='%{y}<br>%{x|%Y-%m}<br>%{z:.2f}<extra></extra>'))
        fig.update_layout(title=label+' by station and month', height=min(1000, max(320, 25*len(rank)+150)), template='plotly_white')
        st.plotly_chart(fig, use_container_width=True)
    eligible=rank.loc[rank.eligible_preliminary, 'station'].tolist()
    if not eligible:
        st.warning('No candidate meets preliminary V4 requirements (5-year span, 48 usable months and chosen daily fraction). Expand candidates or use a shorter period only for exploratory analysis; V4 validation still requires five years.')
    selection=st.multiselect('Stations for network plots and validation (up to 20)', rank.station.tolist(), default=eligible[:15], max_selections=20, key='screen_selection_'+S.key)
    if st.button('Use selected stations', disabled=not selection):
        S.network_selected=selection
        S.pop('scientific_result', None)
        parts=[]
        p, cb=progress('Preparing daily coordinate plots')
        for i, code in enumerate(selection):
            try:
                parts.append(e.gnss_one(code, S.start, S.end))
            except Exception as exc: st.warning(f'{code}: {exc}')
            cb(i+1, len(selection))
        p.empty()
        if parts:
            S.gnss=pd.concat(parts, ignore_index=True)
            S.gnss.to_csv(out/'gnss_daily.csv', index=False)
            st.success('Network selected. Open Scientific validation to use these candidates.')
    st.download_button('Export station screening CSV', rank.to_csv(index=False), 'station_availability.csv', 'text/csv')
    st.download_button('Export monthly availability CSV', m.to_csv(index=False), 'monthly_availability.csv', 'text/csv')


def plots(S):
    if 'gnss' not in S:
        return
    st.subheader('Station displacement explorer')
    df=S.gnss
    code=st.selectbox('GNSS station', sorted(df.station.unique()), key='network_plot_station')
    mode=st.radio('Displacement view', ['Raw relative to period median', 'Detrended (linear trend removed)'], horizontal=True)
    d=gap_series(df[df.station==code], S.start, S.end, mode.startswith('Detrended'))
    if mode.startswith('Detrended') and d[['East_mm', 'North_mm', 'Up_mm']].isna().all().any():
        st.warning('Trend fit requires at least one year and a full-rank seasonal design; insufficient components are blank.')
    fig=make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.07, subplot_titles=['East', 'North', 'Up'])
    for i, (col, color) in enumerate(zip(['East_mm', 'North_mm', 'Up_mm'], ['#2879b8', '#d38b37', '#008c80']), 1):
        fig.add_trace(go.Scatter(x=d.date, y=d[col], name=col, mode='lines+markers', marker={'size':2}, line={'color':color, 'width':1}, connectgaps=False), row=i, col=1)
        fig.update_yaxes(title_text='mm', row=i, col=1)
    fig.update_layout(height=720, template='plotly_white', showlegend=False, title=f'{code} · {mode}')
    fig.update_xaxes(title_text='Date', row=3, col=1)
    st.plotly_chart(fig, use_container_width=True)
    st.caption('Missing days break the lines. Detrending fits intercept, linear trend and seasonal terms, removes only intercept/trend. Not offset- or loading-corrected.')
    monthly=e.monthly_gnss(df)
    m=monthly.set_index('month').reindex(pd.date_range(pd.Timestamp(S.start).replace(day=1), S.end, freq='MS')).rename_axis('month').reset_index()
    st.plotly_chart(px.bar(m, x='month', y='stations', title='Contributing stations per month'), use_container_width=True)
    st.subheader('Stacked station Up displacement')
    stations=st.multiselect('Stations in stack', sorted(df.station.unique()), default=sorted(df.station.unique())[:6], max_selections=12, key='stack_stations')
    if stations:
        stack=make_subplots(rows=len(stations), cols=1, shared_xaxes=True, subplot_titles=stations, vertical_spacing=min(.035, .5/max(len(stations), 1)))
        for i, station in enumerate(stations, 1):
            v=gap_series(df[df.station==station], S.start, S.end, mode.startswith('Detrended'))
            stack.add_trace(go.Scatter(x=v.date, y=v.Up_mm, mode='lines', connectgaps=False, line={'width':1, 'color':'#008c80'}, name=station), row=i, col=1)
            stack.update_yaxes(title_text='mm', row=i, col=1)
        stack.update_layout(height=max(360, 165*len(stations)), showlegend=False, template='plotly_white', title='Station-by-station Up · '+mode)
        st.plotly_chart(stack, use_container_width=True)
    st.download_button('Export displayed station series', d.to_csv(index=False), f'{code}_display.csv', 'text/csv')
