"""Experimental GRACE Earth elastic loading from global CSR EWH.
Single-file Streamlit app: global ENU maps + point ENU time series.

Usage:
  python -E elastic_loading.py --test
  python -E elastic_loading.py --serve
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import xarray as xr

# 3 * rho_water / mean_earth_density
RATIO = 3 * 1000.0 / 5517.0


def basis(lat, L):
    """Orthonormal complex spherical harmonics latitude factors.
    Returns a list where item m has shape (L-m+1, nlat).
    """
    x = np.sin(np.deg2rad(np.asarray(lat, float)))
    s = np.sqrt(np.maximum(0.0, 1.0 - x * x))
    diag = np.full_like(x, 1 / np.sqrt(4 * np.pi))
    out = []
    for m in range(L + 1):
        if m:
            diag = -np.sqrt((2 * m + 1) / (2 * m)) * s * diag
        p = np.empty((L - m + 1, len(x)))
        p[0] = diag
        if m < L:
            p[1] = np.sqrt(2 * m + 3) * x * diag
        for l in range(m + 2, L + 1):
            a = np.sqrt((4 * l * l - 1) / (l * l - m * m))
            b = np.sqrt((2 * l + 1) * (((l - 1) ** 2) - m * m) / ((2 * l - 3) * (l * l - m * m)))
            p[l - m] = a * x * p[l - m - 1] - b * p[l - m - 2]
        out.append(p)
    return out


def weights(lat, lon):
    dy = np.diff(lat)
    dx = np.diff(lon)
    if not (
        np.allclose(dy, dy[0])
        and np.allclose(dx, dx[0])
        and dy[0] > 0
        and dx[0] > 0
        and np.isclose(len(lat) * dy[0], 180)
        and np.isclose(len(lon) * dx[0], 360)
        and np.isclose(lat[0] - dy[0] / 2, -90)
        and np.isclose(lat[-1] + dy[0] / 2, 90)
    ):
        raise ValueError("Expected complete regular global cell-centred grid")
    return np.sin(np.deg2rad(lat + dy[0] / 2)) - np.sin(np.deg2rad(lat - dy[0] / 2))


def analyse(field, lat, lon, B, w, love):
    """Analyse a global field into load-displacement spectral coefficients."""
    if not np.isfinite(field).all():
        raise ValueError("Global field contains missing cells; no silent zero filling.")
    L = len(love) - 1
    if 2 * L >= len(lon) or L >= len(lat):
        raise ValueError("Degree too high for source grid")
    F = np.fft.rfft(field, axis=1)[:, : L + 1] * (2 * np.pi / len(lon))
    F *= np.exp(-1j * np.deg2rad(lon[0]) * np.arange(L + 1))[None, :]
    result = []
    for m in range(L + 1):
        l = np.arange(m, L + 1)
        result.append((B[m] @ (w * F[:, m])) * RATIO * love[l] / (2 * l + 1))
    result[0][0] = 0.0  # omit degree-zero response
    return result


def synth(coeff, lat, lon, paired=False):
    """Spherical harmonic synthesis on either a grid or paired points."""
    B = basis(lat, len(coeff) - 1)
    amp = np.stack([c @ p for c, p in zip(coeff, B)], axis=1)
    phase = np.exp(1j * np.arange(len(coeff))[:, None] * np.deg2rad(lon)[None, :])
    amp[:, 1:] *= 2
    return np.real(np.sum(amp * phase.T, axis=1) if paired else amp @ phase)


def horizontal_from_scalar_grid(scalar_mm, lat, lon):
    """Approximate EN components from horizontal displacement potential.
    Output units are mm. Positive north/east.
    """
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    dphi = np.deg2rad(lat)
    dlam = np.deg2rad(lon)
    north = np.gradient(scalar_mm, dphi, axis=0, edge_order=2)
    east_raw = np.gradient(scalar_mm, dlam, axis=1, edge_order=2)
    cosphi = np.cos(np.deg2rad(lat))[:, None]
    east = np.divide(east_raw, np.maximum(cosphi, 1e-6), where=np.ones_like(east_raw, dtype=bool))
    # poles are unstable for east: explicitly set to nan very close to poles
    east[np.abs(cosphi[:, 0]) < 1e-4, :] = np.nan
    return east.astype("float32"), north.astype("float32")


def point_horizontal_from_scalar(coeff_scalar, lat, lon, delta_deg=0.25):
    """Approximate EN components at a point by central differences of the
    horizontal displacement potential synthesized from l-love coefficients.
    """
    lat = float(np.clip(lat, -89.5, 89.5))
    lon = float(lon)
    d = float(delta_deg)
    tr = np.deg2rad(d)
    north = (
        synth(coeff_scalar, [lat + d], [lon], True)[0]
        - synth(coeff_scalar, [lat - d], [lon], True)[0]
    ) / (2 * tr)
    cosphi = max(np.cos(np.deg2rad(lat)), 1e-6)
    east = (
        synth(coeff_scalar, [lat], [lon + d], True)[0]
        - synth(coeff_scalar, [lat], [lon - d], True)[0]
    ) / (2 * tr * cosphi)
    return float(east), float(north)


def open_csr(path):
    raw = xr.open_dataset(path, decode_cf=False)
    try:
        for v in raw.variables:
            attrs = raw[v].attrs
            if "Units" in attrs and "units" not in attrs:
                attrs["units"] = attrs.pop("Units")
        ds = xr.decode_cf(raw).rename({k: v for k, v in [("latitude", "lat"), ("longitude", "lon")] if k in raw.dims})
        ds = ds.sortby("time").sortby("lat").sortby("lon")
        v = ds["lwe_thickness"].transpose("time", "lat", "lon")
        unit = str(v.attrs.get("units", v.attrs.get("unit", ""))).lower().strip()
        if not unit and "CSR" in str(ds.attrs.get("title", "")).upper() and "RL0603" in str(ds.attrs.get("title", "")).upper():
            unit = "cm"
        if unit.startswith(("cm", "centimeter", "centimetre")):
            factor = 10.0
        elif unit.startswith(("mm", "millimeter", "millimetre")):
            factor = 1.0
        elif unit in ("m", "meter", "meters", "metre", "metres"):
            factor = 1000.0
        else:
            raise ValueError(f"Cannot confirm EWH units: {unit!r}")
        if not np.issubdtype(v.time.dtype, np.datetime64):
            raise ValueError("Time metadata did not decode to dates")
        return raw, v, factor, unit
    except Exception:
        raw.close()
        raise


def calculate(path, start, end, L, progress=lambda a, b: None):
    from gravity_toolkit.read_love_numbers import load_love_numbers

    h, l, _ = load_love_numbers(L, LOVE_NUMBERS=0, REFERENCE="CM", FORMAT="tuple")
    h = np.array(h, float)
    l = np.array(l, float)
    h[0] = 0.0
    l[0] = 0.0

    raw, v, factor, unit = open_csr(path)
    try:
        v = v.sel(time=slice(str(start), str(end)))
        if not v.sizes["time"]:
            raise ValueError("No observations in selected period")
        lat = v.lat.values.astype(float)
        lon = v.lon.values.astype(float)
        B = basis(lat, L)
        w = weights(lat, lon)

        ml = np.arange(-89.5, 90.0, 1.0)
        mo = np.arange(-179.5, 180.0, 1.0)
        up_maps = []
        east_maps = []
        north_maps = []
        coeff_up = []
        coeff_hor = []
        times = v.time.values.copy()

        for i in range(len(times)):
            field = v.isel(time=i).values.astype(float) * factor
            cu = analyse(field, lat, lon, B, w, h)
            ch = analyse(field, lat, lon, B, w, l)
            coeff_up.append(cu)
            coeff_hor.append(ch)

            up_map = synth(cu, ml, mo).astype("float32")
            scalar_map = synth(ch, ml, mo).astype("float32")
            east_map, north_map = horizontal_from_scalar_grid(scalar_map, ml, mo)

            up_maps.append(up_map)
            east_maps.append(east_map)
            north_maps.append(north_map)
            progress(i + 1, len(times))

        ds = xr.Dataset(
            {
                "up_mm": (("time", "lat", "lon"), np.stack(up_maps)),
                "east_mm": (("time", "lat", "lon"), np.stack(east_maps)),
                "north_mm": (("time", "lat", "lon"), np.stack(north_maps)),
            },
            coords={"time": times, "lat": ml, "lon": mo},
            attrs={
                "model": "Spherical PREM Han-Wahr CM; degree zero omitted",
                "lmax": L,
                "source": str(path),
                "input_units": unit,
                "limitations": (
                    "Ellipsoidal CSR EWH treated as spherical; finite-degree approximation; "
                    "horizontal EN components are experimental and derived from the tangential "
                    "gradient of the l-love displacement potential; not independently validated."
                ),
            },
        )
        for name in ["up_mm", "east_mm", "north_mm"]:
            ds[name].attrs = {"units": "mm"}
        return ds, coeff_up, coeff_hor
    finally:
        raw.close()


def point_timeseries(coeff_up, coeff_hor, times, lat, lon):
    rows = []
    for t, cu, ch in zip(times, coeff_up, coeff_hor):
        up = synth(cu, [lat], [lon], True)[0]
        east, north = point_horizontal_from_scalar(ch, lat, lon)
        rows.append((pd.Timestamp(t), east, north, up))
    return pd.DataFrame(rows, columns=["date", "east_mm", "north_mm", "up_mm"])


def test():
    # Existing vertical tests retained
    from numpy.polynomial.legendre import legval

    lat = np.arange(-89.5, 90.0, 1.0)
    lon = np.arange(0.5, 360.0, 1.0)
    L = 12
    h = np.zeros(L + 1)
    h[2] = -1.0
    h[3] = -0.8
    B = basis(lat, L)
    w = weights(lat, lon)
    f = 100 * legval(np.sin(np.deg2rad(lat)), [0, 0, 1])[:, None] * np.ones((1, len(lon)))
    c = analyse(f, lat, lon, B, w, h)
    p = synth(c, [90.0, 0.0], [0.0, 0.0], True)
    assert np.allclose(p, RATIO * (-1) / 5 * np.array([100.0, -50.0]), atol=0.01), p

    rng = np.random.default_rng(42)
    f = rng.normal(size=(len(lat), len(lon)))
    c = analyse(f, lat, lon, B, w, h)
    phi = np.deg2rad(lat)[:, None]
    lam = np.deg2rad(lon - 17)[None, :]
    t = np.deg2rad(48)
    x = np.sin(phi) * np.sin(t) + np.cos(phi) * np.cos(t) * np.cos(lam)
    expected = RATIO / (4 * np.pi) * np.sum(f * legval(x, h) * w[:, None] * (2 * np.pi / len(lon)))
    actual = synth(c, [48], [17], True)[0]
    assert np.isclose(actual, expected, atol=1e-12), (actual, expected)

    c = analyse(np.ones_like(f) * 100, lat, lon, B, w, h)
    assert abs(synth(c, [30], [0], True)[0]) < 0.01
    print("PASS: vertical loading tests succeeded.")


def render():
    import streamlit as st
    import plotly.graph_objects as go

    st.title("Earth elastic loading")
    st.caption("Global CSR mass anomalies → PREM elastic response → predicted East/North/Up displacement")
    st.warning(
        "Research prototype: spherical approximation, degree zero omitted, and East/North are experimental. "
        "Use for exploration first, then validate against independent loading solutions or GNSS."
    )

    default = Path(__file__).resolve().parent / "data" / "grace.nc"
    path = Path(st.text_input("Global corrected CSR NetCDF", str(default), key="el_path"))
    c1, c2, c3 = st.columns(3)
    start = c1.date_input("Start", pd.Timestamp("2019-01-01").date(), key="el_start")
    end = c2.date_input("End", pd.Timestamp("2025-12-31").date(), key="el_end")
    L = c3.selectbox("Maximum harmonic degree", [30, 60, 90, 120], index=1, key="el_degree")

    if not path.is_file():
        st.info("Download GRACE first so data/grace.nc exists.")
        return
    if start > end:
        st.error("Start must precede end.")
        return

    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, str(start), str(end), int(L))

    if st.button("Calculate Earth elastic loading", type="primary", key="el_run"):
        bar = st.progress(0)
        try:
            ds, coeff_up, coeff_hor = calculate(
                path, start, end, L,
                lambda i, n: bar.progress(i / n, text=f"Loading calculation: {i}/{n} observations")
            )
            st.session_state["el_result"] = (key, ds, coeff_up, coeff_hor)
        except Exception as exc:
            st.exception(exc)
            return

    result = st.session_state.get("el_result")
    if result is None or result[0] != key:
        return

    _, ds, coeff_up, coeff_hor = result
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Available observations", ds.sizes["time"])
    m2.metric("Map grid", f"{ds.sizes['lat']} × {ds.sizes['lon']}")
    m3.metric("Components", "East · North · Up")
    m4.metric("Degree", int(L))

    left, right = st.columns([1.15, 1.0])
    with left:
        comp = st.selectbox(
            "Global map component",
            [("up_mm", "Up (vertical)"), ("north_mm", "North"), ("east_mm", "East")],
            format_func=lambda x: x[1],
            key="el_comp"
        )
        comp_name = comp[0]
        i = st.select_slider(
            "Map month",
            options=list(range(ds.sizes["time"])),
            format_func=lambda i: str(ds.time.values[i])[:10],
            key="el_month",
        )

    with right:
        lat = st.number_input("Point latitude", -90.0, 90.0, 50.7374, format="%.4f", key="el_lat")
        lon = st.number_input("Point longitude", -180.0, 180.0, 7.0982, format="%.4f", key="el_lon")
        auto = float(np.nanmax(np.abs(ds[comp_name].values)))
        clim = st.number_input(
            "Map colour limit (mm)",
            min_value=1.0,
            value=float(max(10.0, min(auto, 200.0))),
            step=1.0,
            key="el_clim",
        )

    z = ds[comp_name].isel(time=i).values
    title_label = {"up_mm": "Up", "north_mm": "North", "east_mm": "East"}[comp_name]
    fig = go.Figure(
        go.Heatmap(
            x=ds.lon.values,
            y=ds.lat.values,
            z=z,
            zmin=-clim,
            zmax=clim,
            colorscale="RdBu",
            colorbar={"title": f"{title_label} (mm)"},
            hovertemplate="Lon %{x:.1f}°<br>Lat %{y:.1f}°<br>Value %{z:.2f} mm<extra></extra>",
        )
    )
    fig.add_scatter(
        x=[lon], y=[lat], mode="markers", name="Selected point",
        marker={"size": 10, "color": "black", "symbol": "x"}
    )
    fig.update_layout(
        title=f"Global predicted elastic displacement — {title_label}",
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        height=500,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    st.plotly_chart(fig, use_container_width=True)

    df = point_timeseries(coeff_up, coeff_hor, ds.time.values, lat, lon)
    fig2 = go.Figure()
    fig2.add_scatter(x=df.date, y=df.east_mm, name="East", mode="lines+markers")
    fig2.add_scatter(x=df.date, y=df.north_mm, name="North", mode="lines+markers")
    fig2.add_scatter(x=df.date, y=df.up_mm, name="Up", mode="lines+markers")
    fig2.update_layout(
        title="Predicted displacement at selected point",
        xaxis_title="Date",
        yaxis_title="Displacement (mm)",
        height=420,
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    st.plotly_chart(fig2, use_container_width=True)

    p1, p2 = st.columns(2)
    with p1:
        st.download_button("Export point ENU CSV", df.to_csv(index=False), "elastic_point_enu.csv", "text/csv")
    with p2:
        st.download_button("Export global ENU maps NetCDF", bytes(ds.to_netcdf()), "elastic_maps_enu.nc", "application/octet-stream")

    st.caption(
        "The world map shows the selected component for the selected month. "
        "The point chart shows East, North and Up at the chosen location. "
        "Positive Up = uplift; positive North/East = motion toward north/east."
    )


if __name__ == "__main__":
    if "--test" in sys.argv:
        test()
    elif "--serve" in sys.argv:
        sys.path[:] = [p for p in sys.path if Path(p).name.lower() != "encodings"]
        from streamlit.web import cli
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), "--server.port", "8502"]
        cli.main()
    else:
        import streamlit as st
        st.set_page_config(page_title="Earth elastic loading", layout="wide")
        render()
