"""
ACE2 / EAM Training Data Diagnostics
======================================
Produces diagnostic figures matching the style of:
  https://mahf708.github.io/share/v3LRpiControlSamudrACE/
  https://mahf708.github.io/share/fme_output_eam/

Dataset variables (ACE/EAM long-name convention):
  Surface 2D : TS, PS, LHFLX, SHFLX, ICEFRAC, LANDFRAC, OCNFRAC, PHIS
  Precipitation: surface_precipitation_rate
  Radiation  : SOLIN, FLUT, FLDS, FSDS
               surface_upward_longwave_flux, surface_upward_shortwave_flux
               top_of_atmos_upward_shortwave_flux
  Water      : total_water_path, tendency_of_total_water_path
               tendency_of_total_water_path_due_to_advection
  Vertical   : T_0..T_7   specific_total_water_0..7   U_0..U_7   V_0..V_7
               bk_0..bk_8  (hybrid sigma coefficients)
               (level 0 = model top, level 7 = near-surface)

Usage
-----
    python ace2_analysis.py path/to/data.nc [--outdir figs]
    python ace2_analysis.py path/to/data.zarr [--outdir figs]
    python ace2_analysis.py path/to/data.nc --plots drift toa precip vertical_T
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

plt.rcParams.update({"figure.dpi": 150, "font.size": 11})

_LAT_NAMES = ("lat", "latitude", "LAT", "LATITUDE")
_LON_NAMES = ("lon", "longitude", "LON", "LONGITUDE")
LAYER_COLORS = plt.cm.turbo(np.linspace(0.05, 0.95, 8))


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def load_dataset(path):
    p = Path(path)
    if p.suffix == ".zarr" or (p.is_dir() and not p.suffix):
        return xr.open_zarr(path, consolidated=True)
    return xr.open_dataset(path, engine="netcdf4")


def find_coord(ds, candidates):
    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name
    raise KeyError(f"None of {candidates} found in dataset.")


def lat_weights(lat):
    return np.cos(np.deg2rad(lat))


def global_mean(da, lat_name, lon_name):
    w = lat_weights(da[lat_name])
    return da.weighted(w).mean(dim=[lat_name, lon_name])


def time_to_decimal_year(time_coord):
    import pandas as pd
    vals = time_coord.values
    try:
        import cftime
        if isinstance(vals.flat[0], cftime.datetime):
            return np.array(
                [t.year + (t.month - 1) / 12 + (t.day - 1) / 365
                 for t in vals.ravel()]
            )
    except (ImportError, IndexError):
        pass
    dt = pd.DatetimeIndex(vals)
    return dt.year.values + (dt.month.values - 1) / 12 + (dt.day.values - 1) / 365


def linear_trend(x, y):
    p = np.polyfit(x, y, 1)
    return p[0], p[1]


def find_level_vars(ds, prefix):
    return sorted(
        [v for v in ds.data_vars
         if v.startswith(prefix + "_") and v[len(prefix) + 1:].isdigit()],
        key=lambda v: int(v.split("_")[-1]),
    )


def prect_mm_per_day(ds, var="surface_precipitation_rate"):
    da = ds[var]
    units = da.attrs.get("units", "")
    # convert m/s or kg/m2/s to mm/day
    if "m/s" in units or "m s" in units or "kg m-2 s-1" in units or "kg/m2/s" in units:
        da = da * 86400.0
        da.attrs["units"] = "mm/day"
    return da


# Long-name alias used in this dataset
_FSUTOA = "top_of_atmos_upward_shortwave_flux"
_FLUS   = "surface_upward_longwave_flux"
_FSUS   = "surface_upward_shortwave_flux"
_PRECT  = "surface_precipitation_rate"


def restom(ds):
    needed = {"SOLIN", _FSUTOA, "FLUT"}
    if not needed.issubset(ds.data_vars):
        return None
    return ds["SOLIN"] - ds[_FSUTOA] - ds["FLUT"]


def make_map(ax, data, lat, lon, title="", cmap="RdBu_r",
             cbar_label="", vmin=None, vmax=None, symmetric=False):
    vals = data.values
    if symmetric:
        lim = np.nanpercentile(np.abs(vals), 99)
        vmin, vmax = -lim, lim
    im = ax.pcolormesh(lon, lat, vals, cmap=cmap, shading="auto",
                       vmin=vmin, vmax=vmax)
    plt.colorbar(im, ax=ax, label=cbar_label, pad=0.02, shrink=0.85,
                 fraction=0.046)
    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    return im


def save(fig, outdir, name):
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved  {path}")


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------

def plot_climate_drift(ds, lat_name, lon_name, outdir):
    """01 -- Global-mean TS time series + detrended anomaly."""
    if "TS" not in ds:
        print("  [skip] TS not found")
        return
    ts_gm = global_mean(ds["TS"], lat_name, lon_name)
    t = time_to_decimal_year(ds["time"])
    y = ts_gm.values
    slope, icept = linear_trend(t, y)
    trend = slope * t + icept

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

    ax = axes[0]
    ax.plot(t, y, lw=0.8, color="steelblue")
    ax.plot(t, trend, "--", color="darkred", lw=1.5,
            label=f"Full trend: {slope * 100:.3f} K/century")
    ax.set_ylabel("TS (K)")
    ax.set_title(
        f"Global Mean Surface Temperature -- Full Simulation (N={len(t)} steps)")
    ax.legend(fontsize=9)
    ax.grid(True, linewidth=0.4)

    ax = axes[1]
    ax.plot(t, y - trend, lw=0.8, color="steelblue")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("TS anomaly (K)")
    ax.set_title("Detrended Global Mean TS")
    ax.grid(True, linewidth=0.4)

    fig.tight_layout()
    save(fig, outdir, "05_climate_drift.png")


def plot_toa_energy_balance(ds, lat_name, lon_name, outdir):
    """02 -- RESTOM = SOLIN - FSUTOA - FLUT global-mean time series."""
    RT = restom(ds)
    if RT is None:
        print("  [skip] needs SOLIN, FSUTOA, FLUT")
        return
    t = time_to_decimal_year(ds["time"])
    rt_gm = global_mean(RT, lat_name, lon_name).values
    mean_solin = float(global_mean(ds["SOLIN"], lat_name, lon_name).mean())

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(t, rt_gm, lw=0.8, color="steelblue",
            label="RESTOM (SOLIN - SW_up - FLUT)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("W/m2")
    ax.set_title(f"TOA Radiative Imbalance (SOLIN = {mean_solin:.2f} W/m2)")
    ax.legend(fontsize=9)
    ax.grid(True, linewidth=0.4)
    fig.tight_layout()
    save(fig, outdir, "05_toa_energy_balance.png")


def plot_restom_map(ds, lat_name, lon_name, outdir):
    """03 -- Time-mean RESTOM spatial map."""
    RT = restom(ds)
    if RT is None:
        print("  [skip] RESTOM needs SOLIN, FSUTOA, FLUT")
        return
    lat, lon = ds[lat_name].values, ds[lon_name].values
    fig, ax = plt.subplots(figsize=(10, 5))
    make_map(ax, RT.mean("time"), lat, lon,
             title="Time-Mean RESTOM (W/m2)", cmap="RdBu_r",
             cbar_label="W/m2", symmetric=True)
    fig.tight_layout()
    save(fig, outdir, "06_toa_restom_map.png")


def plot_precip_patterns(ds, lat_name, lon_name, outdir):
    """05 -- Time-mean surface_precipitation_rate map + zonal-mean ITCZ profile."""
    if _PRECT not in ds:
        print(f"  [skip] {_PRECT} not found")
        return
    prect = prect_mm_per_day(ds)
    prect_mean = prect.mean("time")
    lat, lon = ds[lat_name].values, ds[lon_name].values

    units_label = prect.attrs.get("units", "mm/day")
    fig, axes = plt.subplots(2, 1, figsize=(11, 9))

    make_map(axes[0], prect_mean, lat, lon,
             title="Time-Mean Surface Precipitation Rate", cmap="Blues",
             cbar_label=units_label, vmin=0)

    ax = axes[1]
    zonal = prect_mean.mean(dim=lon_name).values
    ax.fill_between(lat, 0, zonal, color="steelblue", alpha=0.35)
    ax.plot(lat, zonal, color="k", lw=1.5)
    peak_lat = lat[np.argmax(zonal)]
    ax.axvline(peak_lat, color="darkred", ls="--", lw=1.5,
               label=f"ITCZ peak: {peak_lat:.1f} deg")
    gm = float(prect_mean.weighted(lat_weights(ds[lat_name])).mean())
    ax.text(0.98, 0.97, f"Global mean: {gm:.2f} {units_label}",
            transform=ax.transAxes, ha="right", va="top",
            bbox=dict(boxstyle="round", fc="wheat", alpha=0.8), fontsize=9)
    ax.set_xlabel("Latitude (deg)")
    ax.set_ylabel(f"Precip ({units_label})")
    ax.set_title("Zonal-Mean Precipitation -- ITCZ Structure")
    ax.legend(fontsize=9)
    ax.grid(True, linewidth=0.4)

    fig.tight_layout()
    save(fig, outdir, "09_precip_patterns.png")


def plot_ts_std(ds, lat_name, lon_name, outdir):
    """09 -- Interannual TS standard deviation map."""
    if "TS" not in ds:
        print("  [skip] TS not found")
        return
    ts_ann = ds["TS"].resample(time="YE").mean()
    lat, lon = ds[lat_name].values, ds[lon_name].values
    fig, ax = plt.subplots(figsize=(11, 5))
    make_map(ax, ts_ann.std("time"), lat, lon,
             title="Interannual TS Standard Deviation (K)",
             cmap="YlOrRd", cbar_label="K", vmin=0)
    fig.tight_layout()
    save(fig, outdir, "12_ts_interannual_std.png")


def plot_vertical_layer_panels(ds, lat_name, lon_name, prefix, unit,
                               n_levels, outdir, fig_num, title_base):
    """
    2x4 panel -- one subplot per model level.
    Each panel: time-mean zonal-mean profile, variable on x-axis, latitude on y.
    Matches style of 13_vertical_temperature.png.
    """
    level_vars = find_level_vars(ds, prefix)[:n_levels]
    if not level_vars:
        print(f"  [skip] no {prefix}_* variables")
        return
    n = len(level_vars)
    ncols, nrows = 4, int(np.ceil(n / 4))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows),
                             sharey=True)
    axes = np.array(axes).reshape(nrows, ncols)
    lat = ds[lat_name].values

    for idx, vname in enumerate(level_vars):
        ax = axes[idx // ncols][idx % ncols]
        da = ds[vname].mean("time").mean(dim=lon_name)
        ax.plot(da.values, lat, color="steelblue", lw=1.5)
        ax.set_title(vname)
        ax.set_xlabel(unit)
        ax.set_ylabel("Latitude" if idx % ncols == 0 else "")
        ax.grid(True, linewidth=0.3)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(
        f"{title_base} by Vertical Layer "
        f"({prefix}_0=top, {prefix}_{n - 1}=near-sfc)",
        fontsize=13, y=1.01,
    )
    fig.tight_layout()
    slug = title_base.lower().replace(" ", "_")
    save(fig, outdir, f"{fig_num}_{slug}.png")


def plot_vertical_overlay(ds, lat_name, lon_name, prefix, unit, n_levels,
                          outdir, fig_num, title):
    """
    All levels overlaid on one axis -- lat (x) vs variable value (y).
    Matches eam_h0_T_zonal_mean.png style.
    """
    level_vars = find_level_vars(ds, prefix)[:n_levels]
    if not level_vars:
        return
    lat = ds[lat_name].values
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, vname in enumerate(level_vars):
        da = ds[vname].mean("time").mean(dim=lon_name)
        ax.plot(lat, da.values, color=LAYER_COLORS[i], lw=2, label=vname)
    ax.set_xlabel("Latitude")
    ax.set_ylabel(unit)
    ax.set_title(title)
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, linewidth=0.4)
    fig.tight_layout()
    save(fig, outdir, f"{fig_num}_{prefix}_zonal_overlay.png")


def plot_surface_pressure(ds, lat_name, lon_name, outdir):
    """17 -- Time-mean PS map + global-mean PS time series."""
    if "PS" not in ds:
        print("  [skip] PS not found")
        return
    lat, lon = ds[lat_name].values, ds[lon_name].values
    t = time_to_decimal_year(ds["time"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    make_map(axes[0], ds["PS"].mean("time"), lat, lon,
             title="Time-Mean Surface Pressure (Pa)",
             cmap="RdYlBu_r", cbar_label="Pa")
    axes[1].plot(t, global_mean(ds["PS"], lat_name, lon_name).values,
                 lw=0.9, color="steelblue")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Pa")
    axes[1].set_title("Global-Mean Surface Pressure")
    axes[1].grid(True, linewidth=0.4)
    fig.tight_layout()
    save(fig, outdir, "14_surface_pressure.png")


def plot_radiation_maps(ds, lat_name, lon_name, outdir):
    """18 -- 2x3 grid of time-mean radiation budget component maps."""
    rad_vars = [
        ("FSDS",   "Downwelling SW at Surface",  "hot"),
        ("FLDS",   "Downwelling LW at Surface",  "hot"),
        ("FLUT",   "Outgoing LW at TOA",         "hot"),
        (_FSUTOA,  "Reflected SW at TOA",        "hot"),
        (_FLUS,    "Upwelling LW at Surface",    "hot"),
        (_FSUS,    "Upwelling SW at Surface",    "hot"),
    ]
    available = [(v, t, c) for v, t, c in rad_vars if v in ds]
    if not available:
        print("  [skip] no radiation variables found")
        return

    n = len(available)
    ncols, nrows = 3, int(np.ceil(n / 3))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.5 * nrows))
    axes = np.array(axes).reshape(nrows, ncols)
    lat, lon = ds[lat_name].values, ds[lon_name].values

    for idx, (vname, title, cmap) in enumerate(available):
        make_map(axes[idx // ncols][idx % ncols],
                 ds[vname].mean("time"), lat, lon,
                 title=title, cmap=cmap, cbar_label="W/m2", vmin=0)
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle("Time-Mean Radiation Budget Components (W/m2)", fontsize=14)
    fig.tight_layout()
    save(fig, outdir, "07_radiation_maps.png")


def plot_surface_energy_balance(ds, lat_name, lon_name, outdir):
    """20 -- Net surface energy balance, LHFLX, and SHFLX maps."""
    lat, lon = ds[lat_name].values, ds[lon_name].values
    panels = []

    if {"FLDS", "FSDS", _FLUS, _FSUS}.issubset(ds.data_vars):
        net = (ds["FLDS"] + ds["FSDS"] - ds[_FLUS] - ds[_FSUS]).mean("time")
        if "LHFLX" in ds:
            net = net - ds["LHFLX"].mean("time")
        if "SHFLX" in ds:
            net = net - ds["SHFLX"].mean("time")
        panels.append((net, "Net Surface Energy Balance", "RdBu_r", True))

    if "LHFLX" in ds:
        panels.append(
            (ds["LHFLX"].mean("time"), "Latent Heat Flux", "YlOrRd", False))
    if "SHFLX" in ds:
        panels.append(
            (ds["SHFLX"].mean("time"), "Sensible Heat Flux", "YlOrRd", False))

    if not panels:
        print("  [skip] insufficient surface energy balance vars")
        return

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, (da, title, cmap, sym) in zip(axes, panels):
        make_map(ax, da, lat, lon, title=title,
                 cmap=cmap, cbar_label="W/m2", symmetric=sym)
    fig.tight_layout()
    save(fig, outdir, "08_surface_energy_balance.png")


def plot_seasonal_cycle(ds, lat_name, lon_name, outdir):
    """25 -- TS seasonal amplitude map + lat x month anomaly heatmap."""
    if "TS" not in ds:
        print("  [skip] TS not found")
        return
    lat, lon = ds[lat_name].values, ds[lon_name].values

    monthly_clim = ds["TS"].groupby("time.month").mean("time")
    amp = monthly_clim.max("month") - monthly_clim.min("month")
    zonal = monthly_clim.mean(dim=lon_name)
    zonal_anom = zonal - zonal.mean("month")

    fig, axes = plt.subplots(2, 1, figsize=(11, 10))

    make_map(axes[0], amp, lat, lon,
             title="TS Seasonal Cycle Amplitude (max - min, K)",
             cmap="YlOrRd", cbar_label="K", vmin=0)

    months = np.arange(1, 13)
    im = axes[1].pcolormesh(months, lat, zonal_anom.values.T,
                             cmap="RdBu_r", shading="auto", vmin=-15, vmax=15)
    plt.colorbar(im, ax=axes[1], label="K", pad=0.02, shrink=0.85)
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Latitude")
    axes[1].set_title("Zonal-Mean TS Seasonal Cycle Anomaly (K)")
    axes[1].set_xticks(months)

    fig.tight_layout()
    save(fig, outdir, "13_seasonal_cycle.png")


def plot_ts_climatology(ds, lat_name, lon_name, outdir):
    """26 -- Time-mean TS map."""
    if "TS" not in ds:
        return
    lat, lon = ds[lat_name].values, ds[lon_name].values
    fig, ax = plt.subplots(figsize=(11, 5))
    make_map(ax, ds["TS"].mean("time"), lat, lon,
             title="Time-Mean Surface Temperature (K)",
             cmap="RdYlBu_r", cbar_label="K")
    fig.tight_layout()
    save(fig, outdir, "04_ts_climatology.png")


def plot_water_cycle(ds, lat_name, lon_name, outdir):
    """11 -- Total water path map + tendency time series."""
    lat, lon = ds[lat_name].values, ds[lon_name].values
    t = time_to_decimal_year(ds["time"])

    # --- total_water_path map + global-mean time series ---
    if "total_water_path" in ds:
        twp = ds["total_water_path"]
        units = twp.attrs.get("units", "kg/m2")
        twp_gm = global_mean(twp, lat_name, lon_name).values

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        make_map(axes[0], twp.mean("time"), lat, lon,
                 title="Time-Mean Total Water Path",
                 cmap="YlGnBu", cbar_label=units, vmin=0)
        axes[1].plot(t, twp_gm, lw=0.9, color="steelblue")
        axes[1].set_xlabel("Year")
        axes[1].set_ylabel(units)
        axes[1].set_title("Global-Mean Total Water Path")
        axes[1].grid(True, linewidth=0.4)
        fig.tight_layout()
        save(fig, outdir, "10_water_cycle_total_water_path.png")

    # --- tendency maps side by side ---
    tend_vars = [
        ("tendency_of_total_water_path",
         "Tendency of Total Water Path"),
        ("tendency_of_total_water_path_due_to_advection",
         "Tendency of Total Water Path (Advection)"),
    ]
    available = [(v, t_) for v, t_ in tend_vars if v in ds]
    if available:
        n = len(available)
        fig, axes = plt.subplots(1, n, figsize=(7 * n, 5),
                                 squeeze=False)
        for idx, (vname, title) in enumerate(available):
            da = ds[vname].mean("time")
            units = ds[vname].attrs.get("units", "kg/m2/s")
            make_map(axes[0][idx], da, lat, lon,
                     title=title, cmap="RdBu_r",
                     cbar_label=units, symmetric=True)
        fig.tight_layout()
        save(fig, outdir, "11_water_tendency_maps.png")


# ---------------------------------------------------------------------------
# New climate-state time series plots
# ---------------------------------------------------------------------------

def plot_annual_mean_ts(ds, lat_name, lon_name, outdir):
    """27 -- Annual-mean global TS time series with anomaly and 5-yr running mean."""
    if "TS" not in ds:
        print("  [skip] TS not found")
        return
    ts_gm = global_mean(ds["TS"], lat_name, lon_name)
    try:
        ts_ann = ts_gm.resample(time="1YE").mean()
    except Exception:
        ts_ann = ts_gm.resample(time="1A").mean()
    years = time_to_decimal_year(ts_ann["time"])
    y = ts_ann.values
    ref = float(np.nanmean(y))
    anom = y - ref

    # 5-year running mean (centred)
    def running_mean(arr, w):
        pad = w // 2
        out = np.full_like(arr, np.nan, dtype=float)
        for i in range(len(arr)):
            sl = arr[max(0, i - pad): i + pad + 1]
            out[i] = np.nanmean(sl)
        return out

    slope, icept = linear_trend(years, y)
    trend = slope * years + icept
    rm = running_mean(y, 5)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    ax = axes[0]
    ax.bar(years, y - ref, width=0.8, color="steelblue", alpha=0.55, label="Annual mean anomaly")
    ax.plot(years, rm - ref, color="darkred", lw=2, label="5-yr running mean")
    ax.plot(years, trend - ref, "--", color="black", lw=1.4,
            label=f"Trend: {slope * 100:.3f} K/century")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("TS anomaly (K)")
    ax.set_title("Annual-Mean Global Surface Temperature Anomaly")
    ax.legend(fontsize=9)
    ax.grid(True, linewidth=0.4, alpha=0.6)

    ax = axes[1]
    ax.plot(years, y, lw=1.2, color="steelblue", label="Annual mean TS")
    ax.plot(years, trend, "--", color="darkred", lw=1.4, label="Linear trend")
    ax.set_xlabel("Year")
    ax.set_ylabel("TS (K)")
    ax.set_title("Annual-Mean Global Surface Temperature (absolute)")
    ax.legend(fontsize=9)
    ax.grid(True, linewidth=0.4, alpha=0.6)

    fig.tight_layout()
    save(fig, outdir, "01_annual_mean_ts.png")


def plot_multi_var_annual_means(ds, lat_name, lon_name, outdir):
    """28 -- 4-panel annual-mean time series: TS, PS, PRECT, RESTOM."""
    try:
        resample_freq = "1YE"
        ds["TS"].resample(time=resample_freq).mean()  # test
    except Exception:
        resample_freq = "1A"

    panels = []

    if "TS" in ds:
        ts_gm = global_mean(ds["TS"], lat_name, lon_name)
        ts_ann = ts_gm.resample(time=resample_freq).mean()
        panels.append({"years": time_to_decimal_year(ts_ann["time"]),
                        "y": ts_ann.values, "label": "TS (K)",
                        "title": "Surface Temperature", "color": "steelblue"})

    if "PS" in ds:
        ps_gm = global_mean(ds["PS"], lat_name, lon_name) / 100.0
        ps_ann = ps_gm.resample(time=resample_freq).mean()
        panels.append({"years": time_to_decimal_year(ps_ann["time"]),
                        "y": ps_ann.values, "label": "PS (hPa)",
                        "title": "Surface Pressure", "color": "darkorange"})

    RT = restom(ds)
    if RT is not None:
        rt_gm = global_mean(RT, lat_name, lon_name)
        rt_ann = rt_gm.resample(time=resample_freq).mean()
        panels.append({"years": time_to_decimal_year(rt_ann["time"]),
                        "y": rt_ann.values, "label": "RESTOM (W/m²)",
                        "title": "TOA Net Radiation (RESTOM)", "color": "crimson"})

    if _PRECT in ds:
        prec = prect_mm_per_day(ds)
        pr_gm = global_mean(prec, lat_name, lon_name)
        pr_ann = pr_gm.resample(time=resample_freq).mean()
        panels.append({"years": time_to_decimal_year(pr_ann["time"]),
                        "y": pr_ann.values, "label": "Precip (mm/day)",
                        "title": "Global Precipitation", "color": "teal"})

    if not panels:
        print("  [skip] no variables available for multi-var panel")
        return

    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(13, 3.5 * n), sharex=False)
    if n == 1:
        axes = [axes]

    for ax, p in zip(axes, panels):
        years, y = p["years"], p["y"]
        slope, icept = linear_trend(years, y)
        trend = slope * years + icept
        ax.plot(years, y, lw=1.1, color=p["color"], label=p["label"])
        ax.plot(years, trend, "--", color="black", lw=1.2,
                label=f"Trend: {slope * 100:.4f}/century")
        ax.set_ylabel(p["label"])
        ax.set_title(f"Annual Mean — {p['title']}")
        ax.legend(fontsize=8)
        ax.grid(True, linewidth=0.4, alpha=0.6)
        ax.set_xlabel("Year")

    fig.tight_layout()
    save(fig, outdir, "02_multi_var_annual_means.png")


def plot_annual_cycle(ds, lat_name, lon_name, outdir):
    """29 -- Climatological monthly cycle for TS, PRECT, RESTOM."""
    panels = []

    if "TS" in ds:
        ts_gm = global_mean(ds["TS"], lat_name, lon_name)
        clim = ts_gm.groupby("time.month").mean()
        anom = clim - float(clim.mean())
        panels.append({"months": clim["month"].values,
                        "y": anom.values, "label": "TS anomaly (K)",
                        "title": "Surface Temperature", "color": "steelblue",
                        "hline": True})

    RT = restom(ds)
    if RT is not None:
        rt_gm = global_mean(RT, lat_name, lon_name)
        clim = rt_gm.groupby("time.month").mean()
        panels.append({"months": clim["month"].values,
                        "y": clim.values, "label": "RESTOM (W/m²)",
                        "title": "TOA Net Radiation", "color": "crimson",
                        "hline": True})

    if _PRECT in ds:
        pr_gm = global_mean(prect_mm_per_day(ds), lat_name, lon_name)
        clim = pr_gm.groupby("time.month").mean()
        panels.append({"months": clim["month"].values,
                        "y": clim.values, "label": "Precip (mm/day)",
                        "title": "Global Precipitation", "color": "teal",
                        "hline": False})

    if not panels:
        print("  [skip] no variables for annual cycle")
        return

    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, p in zip(axes, panels):
        ax.plot(p["months"], p["y"], "o-", color=p["color"], lw=1.8,
                markersize=5)
        if p["hline"]:
            ax.axhline(0, color="grey", lw=0.8, ls="--")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(month_labels, fontsize=9)
        ax.set_ylabel(p["label"])
        ax.set_title(f"Monthly Climatology — {p['title']}")
        ax.grid(True, linewidth=0.4, alpha=0.6)

    fig.suptitle("Climatological Annual Cycle", fontsize=13, y=1.02)
    fig.tight_layout()
    save(fig, outdir, "03_annual_cycle.png")


# ---------------------------------------------------------------------------
# Dataset summary
# ---------------------------------------------------------------------------

def summarise(ds):
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"  Dimensions : {dict(ds.dims)}")
    print(f"  Coordinates: {list(ds.coords)}")
    print(f"  Variables  : {len(ds.data_vars)}")
    for vname, var in ds.data_vars.items():
        units = var.attrs.get("units", "-")
        print(f"    {vname:<32s}  {str(var.dims):<40s}  [{units}]")
    print()


# ---------------------------------------------------------------------------
# Intraseasonal diagnostics
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Shared intraseasonal helper
# ---------------------------------------------------------------------------

def _eq_bandpass(ds, var_da, lat_name, lat_band=10.0,
                 low_period=100.0, high_period=20.0):
    """Equatorial mean, deseasonalize, and bandpass filter.
    Returns (anom, filtered, dt_days) — both (time, lon) numpy arrays."""
    from scipy.signal import butter, filtfilt
    import pandas as pd

    lat = ds[lat_name].values
    eq_var = var_da.isel({lat_name: np.abs(lat) <= lat_band})
    w = lat_weights(eq_var[lat_name])
    eq_mean = eq_var.weighted(w).mean(dim=lat_name)

    time_coord = ds["time"]
    try:
        import cftime
        months = xr.DataArray(
            [t.month for t in time_coord.values],
            dims="time", coords={"time": time_coord},
        )
    except Exception:
        months = time_coord.dt.month
    clim = eq_mean.groupby(months).mean("time")
    anom = (eq_mean.groupby(months) - clim).values

    times = time_coord.values
    try:
        import cftime as _cft
        if isinstance(times[0], _cft.datetime):
            dt_days = (times[1] - times[0]).total_seconds() / 86400.0
        else:
            dt_days = float(
                (pd.Timestamp(times[1]) - pd.Timestamp(times[0])
                 ).total_seconds() / 86400.0
            )
    except Exception:
        dt_days = 1.0

    fs = 1.0 / dt_days
    b, a = butter(4, [1.0 / low_period, 1.0 / high_period],
                  btype="band", fs=fs)
    filtered = filtfilt(b, a, anom, axis=0)
    return anom, filtered, dt_days


# ---------------------------------------------------------------------------
# Intraseasonal diagnostics
# ---------------------------------------------------------------------------

def plot_mjo_lag_lon(ds, lat_name, lon_name, outdir):
    """23 -- MJO lag-longitude correlation diagram."""
    if _PRECT not in ds and "FLUT" not in ds:
        print("  [skip] needs surface_precipitation_rate or FLUT")
        return

    var = prect_mm_per_day(ds) if _PRECT in ds else ds["FLUT"]
    var_label = "Precip (mm/day)" if _PRECT in ds else "OLR (W/m²)"

    _, filtered, dt_days = _eq_bandpass(ds, var, lat_name)
    lon = ds[lon_name].values

    # Reference: 80°E (Indian Ocean)
    ref_idx = int(np.argmin(np.abs(lon - 80.0)))
    ref = filtered[:, ref_idx]
    n_t = len(ref)

    max_lag_steps = int(round(40.0 / dt_days))
    lags = np.arange(-max_lag_steps, max_lag_steps + 1)

    corr = np.zeros((len(lags), filtered.shape[1]))
    for li, lag in enumerate(lags):
        if lag > 0:
            r, v = ref[:n_t - lag], filtered[lag:, :]
        elif lag < 0:
            r, v = ref[-lag:], filtered[:n_t + lag, :]
        else:
            r, v = ref, filtered
        r_std = r.std()
        if r_std == 0:
            continue
        v_std = v.std(axis=0)
        r_a = r - r.mean()
        v_a = v - v.mean(axis=0)
        denom = len(r_a) * r_std * np.where(v_std > 0, v_std, 1.0)
        corr[li] = np.dot(r_a, v_a) / denom

    fig, ax = plt.subplots(figsize=(13, 7))
    im = ax.pcolormesh(lon, lags * dt_days, corr,
                       cmap="RdBu_r", vmin=-0.6, vmax=0.6,
                       shading="auto", rasterized=True)
    plt.colorbar(im, ax=ax, label="Lagged correlation", pad=0.02, shrink=0.85)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.axvline(80, color="gray", lw=1.0, ls="--")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Lag (days)  [− leads reference · + follows]")
    ax.set_title(
        f"MJO Lag-Longitude Correlation — Equatorial {var_label}\n"
        "20–100 Day Bandpass · Reference: 80°E (Indian Ocean)"
    )
    ax.grid(True, linewidth=0.3, alpha=0.5)
    fig.tight_layout()
    save(fig, outdir, "23_mjo_lag_longitude.png")


def plot_wk_spectrum(ds, lat_name, lon_name, outdir):
    """24 -- Wheeler-Kiladis wavenumber-frequency power spectrum."""
    from scipy.signal import detrend

    if _PRECT not in ds and "FLUT" not in ds:
        print("  [skip] needs surface_precipitation_rate or FLUT")
        return

    var = prect_mm_per_day(ds) if _PRECT in ds else ds["FLUT"]
    var_label = "Precip" if _PRECT in ds else "OLR"

    # Symmetric equatorial component (15°S–15°N)
    lat = ds[lat_name].values
    eq_var = var.isel({lat_name: np.abs(lat) <= 15.0})
    w = lat_weights(eq_var[lat_name])
    eq_mean = eq_var.weighted(w).mean(dim=lat_name)

    time_coord = ds["time"]
    try:
        import cftime
        months = xr.DataArray(
            [t.month for t in time_coord.values],
            dims="time", coords={"time": time_coord},
        )
    except Exception:
        months = time_coord.dt.month
    clim = eq_mean.groupby(months).mean("time")
    anom = (eq_mean.groupby(months) - clim).values

    import pandas as pd
    times = time_coord.values
    try:
        import cftime as _cft
        if isinstance(times[0], _cft.datetime):
            dt_days = (times[1] - times[0]).total_seconds() / 86400.0
        else:
            dt_days = float(
                (pd.Timestamp(times[1]) - pd.Timestamp(times[0])
                 ).total_seconds() / 86400.0
            )
    except Exception:
        dt_days = 1.0

    n_time, n_lon = anom.shape
    anom = detrend(anom, axis=0) * np.hanning(n_time)[:, np.newaxis]

    # 2D FFT → power, shift both axes
    spec2d = np.fft.fft2(anom)
    power = np.fft.fftshift(np.abs(spec2d) ** 2 / (n_time * n_lon))

    freqs_all = np.fft.fftshift(np.fft.fftfreq(n_time, d=dt_days))
    wvnums = np.fft.fftshift(
        np.fft.fftfreq(n_lon, d=1.0 / n_lon)).astype(int)

    # Positive frequencies only
    pos = freqs_all > 0
    freqs = freqs_all[pos]
    power = power[pos, :]

    # Restrict to useful display range
    wv_mask = (wvnums >= -15) & (wvnums <= 15)
    fr_mask = (freqs >= 1.0 / 96.0) & (freqs <= 0.5)
    wv_plot = wvnums[wv_mask]
    fr_plot = freqs[fr_mask]
    pow_plot = power[np.ix_(fr_mask, wv_mask)]

    # Smooth background with repeated 1-2-1 filter
    def _smooth(arr, n=20):
        k = np.array([0.25, 0.5, 0.25])
        out = arr.copy()
        for _ in range(n):
            for i in range(out.shape[1]):
                out[:, i] = np.convolve(out[:, i], k, mode="same")
            for i in range(out.shape[0]):
                out[i, :] = np.convolve(out[i, :], k, mode="same")
        return out

    bg = _smooth(pow_plot.copy())
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized = np.where(bg > 0, pow_plot / bg, np.nan)

    # Dispersion curves (h = 25 m)
    g, a_e, beta = 9.81, 6.371e6, 2.28e-11
    c = np.sqrt(g * 25)
    k_e = np.linspace(1, 15, 300)
    k_w = np.linspace(-15, -1, 300)
    f_kelvin = (k_e / a_e) * c / (2 * np.pi) * 86400
    f_er_raw = -beta * (k_w / a_e) / (
        (k_w / a_e) ** 2 + 3 * beta / c) / (2 * np.pi) * 86400
    f_er = np.where(f_er_raw > 0, f_er_raw, np.nan)

    fig, ax = plt.subplots(figsize=(11, 8))
    im = ax.pcolormesh(wv_plot, fr_plot, normalized,
                       cmap="YlOrRd", vmin=1.0, vmax=3.0,
                       shading="auto", rasterized=True)
    plt.colorbar(im, ax=ax, label="Power / Background",
                 pad=0.02, shrink=0.85)
    ax.plot(k_e, f_kelvin, color="deepskyblue", lw=1.5,
            label="Kelvin (h=25m)")
    ax.plot(k_w, f_er, color="limegreen", lw=1.5,
            label="ER n=1 (h=25m)")
    ax.plot([1, 3, 3, 1, 1], [1/90, 1/90, 1/30, 1/30, 1/90],
            "k-", lw=2.0, label="MJO (k=1–3, 30–90d)")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("Zonal Wavenumber  (+ eastward / − westward)")
    ax.set_ylabel("Frequency (cycles day⁻¹)")
    ax.set_title(
        f"Wheeler-Kiladis Wavenumber-Frequency Spectrum\n"
        f"Symmetric Equatorial {var_label} (15°S–15°N)"
    )
    ax.set_xlim(-15, 15)
    ax.set_ylim(fr_plot.min(), fr_plot.max())
    ax2 = ax.twinx()
    yticks = np.array([1/90, 1/60, 1/30, 1/20, 1/10, 1/5])
    yticks = yticks[(yticks >= fr_plot.min()) & (yticks <= fr_plot.max())]
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(yticks)
    ax2.set_yticklabels([f"{int(round(1/f))}d" for f in yticks])
    ax2.set_ylabel("Period")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, linewidth=0.3, alpha=0.4)
    fig.tight_layout()
    save(fig, outdir, "24_wk_spectrum.png")


def plot_mjo_composites(ds, lat_name, lon_name, outdir):
    """25 -- MJO phase composites (8 phases, precip-EOF-based index)."""
    from scipy.signal import butter, filtfilt
    from numpy.linalg import svd

    if _PRECT not in ds:
        print(f"  [skip] needs {_PRECT}")
        return

    prect = prect_mm_per_day(ds)
    lat = ds[lat_name].values
    lon = ds[lon_name].values
    time_coord = ds["time"]

    try:
        import cftime
        months = xr.DataArray(
            [t.month for t in time_coord.values],
            dims="time", coords={"time": time_coord},
        )
    except Exception:
        months = time_coord.dt.month
    clim3d = prect.groupby(months).mean("time")
    anom3d = (prect.groupby(months) - clim3d).values  # (T, lat, lon)

    import pandas as pd
    times = time_coord.values
    try:
        import cftime as _cft
        if isinstance(times[0], _cft.datetime):
            dt_days = (times[1] - times[0]).total_seconds() / 86400.0
        else:
            dt_days = float(
                (pd.Timestamp(times[1]) - pd.Timestamp(times[0])
                 ).total_seconds() / 86400.0
            )
    except Exception:
        dt_days = 1.0

    fs = 1.0 / dt_days
    b, a_c = butter(4, [1.0 / 100.0, 1.0 / 20.0], btype="band", fs=fs)

    # Equatorial mean for PC derivation
    eq_mask = np.abs(lat) <= 10.0
    w = np.cos(np.deg2rad(lat[eq_mask]))
    w /= w.sum()
    eq_mean = np.sum(
        anom3d[:, eq_mask, :] * w[np.newaxis, :, np.newaxis], axis=1)
    eq_filt = filtfilt(b, a_c, eq_mean, axis=0)

    # EOF via SVD → PC1 and PC2 define MJO phase space
    eq_norm = eq_filt / (eq_filt.std() + 1e-10)
    U, s, _ = svd(eq_norm, full_matrices=False)
    pc1 = U[:, 0] * s[0]
    pc2 = U[:, 1] * s[1]
    pc1 /= pc1.std()
    pc2 /= pc2.std()

    amplitude = np.sqrt(pc1 ** 2 + pc2 ** 2)
    active = amplitude > 1.0
    phase = (((np.arctan2(pc2, pc1) + np.pi) / (2 * np.pi) * 8
              ).astype(int)) % 8

    # Bandpass full 3D field (vectorized along time axis)
    anom_filt = filtfilt(b, a_c, anom3d, axis=0)

    phase_names = [
        "Phase 1\n(W. Indian Ocean)", "Phase 2\n(Indian Ocean)",
        "Phase 3\n(E. Indian Ocean)", "Phase 4\n(Maritime Continent)",
        "Phase 5\n(W. Pacific)",      "Phase 6\n(C. Pacific)",
        "Phase 7\n(E. Pacific)",      "Phase 8\n(W. Hemisphere)",
    ]
    vlim = 2.0
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    last_im = None
    for ph, ax in enumerate(axes.flatten()):
        mask = active & (phase == ph)
        n_days = int(mask.sum())
        if n_days < 5:
            ax.set_title(f"Phase {ph+1}  (n={n_days}, insufficient)",
                         fontsize=8)
            ax.axis("off")
            continue
        composite = anom_filt[mask].mean(axis=0)
        last_im = ax.pcolormesh(lon, lat, composite, cmap="BrBG",
                                vmin=-vlim, vmax=vlim,
                                shading="auto", rasterized=True)
        ax.set_title(f"{phase_names[ph]}\nn={n_days}", fontsize=8)
        if ph % 4 == 0:
            ax.set_ylabel("Lat")
        if ph >= 4:
            ax.set_xlabel("Lon")

    if last_im is not None:
        fig.colorbar(last_im, ax=axes.ravel().tolist(),
                     label="Precip anomaly (mm/day)",
                     shrink=0.6, pad=0.02)
    fig.suptitle(
        "MJO Phase Composites — 20–100 Day Bandpass Precipitation Anomaly\n"
        "(Phases from precip-EOF index, active MJO: amplitude > 1σ)",
        fontsize=12,
    )
    fig.tight_layout()
    save(fig, outdir, "25_mjo_composites.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ALL_PLOTS = [
    "annual_ts", "multi_annual", "annual_cycle",
    "toa", "restom", "precip", "ts_std",
    "vertical_T", "vertical_STW", "vertical_U", "vertical_V",
    "water_cycle",
    "surface_pressure", "radiation", "surface_energy",
    "seasonal", "ts_clim",
    "mjo_lag_lon", "wk_spectrum", "mjo_composites",
]


def main():
    parser = argparse.ArgumentParser(
        description="ACE2/EAM training data diagnostic plots.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("path", nargs="?", default=None,
                        help="Path to netCDF file or zarr store.")
    parser.add_argument("--outdir", "-o", default="figs",
                        help="Output directory for figures (default: figs/).")
    parser.add_argument(
        "--plots", "-p", nargs="+", choices=ALL_PLOTS, default=ALL_PLOTS,
        metavar="PLOT",
        help=f"Subset of plots to generate. Choices: {' '.join(ALL_PLOTS)}",
    )
    args = parser.parse_args()

    path = args.path
    if path is None:
        path = input("Enter path to ACE2/EAM data file or zarr store: ").strip()
    if not path:
        sys.exit("No path provided.")

    print(f"\nLoading  {path} ...")
    ds = load_dataset(path)
    summarise(ds)

    lat_name = find_coord(ds, _LAT_NAMES)
    lon_name = find_coord(ds, _LON_NAMES)
    print(f"Spatial dims: lat=\'{lat_name}\'  lon=\'{lon_name}\'\n")

    outdir = Path(args.outdir)
    plots = set(args.plots)
    print(f"Generating plots -> {outdir}/\n")

    if "annual_ts"        in plots:
        plot_annual_mean_ts(ds, lat_name, lon_name, outdir)
    if "multi_annual"     in plots:
        plot_multi_var_annual_means(ds, lat_name, lon_name, outdir)
    if "annual_cycle"     in plots:
        plot_annual_cycle(ds, lat_name, lon_name, outdir)
    if "toa"              in plots:
        plot_toa_energy_balance(ds, lat_name, lon_name, outdir)
    if "restom"           in plots:
        plot_restom_map(ds, lat_name, lon_name, outdir)
    if "precip"           in plots:
        plot_precip_patterns(ds, lat_name, lon_name, outdir)
    if "ts_std"           in plots:
        plot_ts_std(ds, lat_name, lon_name, outdir)
    if "vertical_T"       in plots:
        plot_vertical_layer_panels(ds, lat_name, lon_name, "T", "K", 8,
                                   outdir, "19", "Vertical Temperature")
        plot_vertical_overlay(
            ds, lat_name, lon_name, "T", "K", 8, outdir, "20",
            "Zonal-Mean Temperature by Layer (T_0=top, T_7=near-sfc)")
    if "vertical_STW"     in plots:
        prefix = "specific_total_water"
        if find_level_vars(ds, prefix):
            plot_vertical_layer_panels(
                ds, lat_name, lon_name, prefix, "kg/kg", 8,
                outdir, "21", "Vertical Moisture")
            plot_vertical_overlay(
                ds, lat_name, lon_name, prefix, "kg/kg", 8, outdir, "22",
                "Zonal-Mean Specific Total Water by Layer")
        else:
            print("  [skip] no STW_* / specific_total_water_* variables")
    if "vertical_U"       in plots:
        plot_vertical_layer_panels(ds, lat_name, lon_name, "U", "m/s", 8,
                                   outdir, "15", "Zonal Wind")
        plot_vertical_overlay(
            ds, lat_name, lon_name, "U", "m/s", 8, outdir, "16",
            "Zonal-Mean Zonal Wind by Layer (U_0=top, U_7=near-sfc)")
    if "vertical_V"       in plots:
        plot_vertical_layer_panels(ds, lat_name, lon_name, "V", "m/s", 8,
                                   outdir, "17", "Meridional Wind")
        plot_vertical_overlay(
            ds, lat_name, lon_name, "V", "m/s", 8, outdir, "18",
            "Zonal-Mean Meridional Wind by Layer (V_0=top, V_7=near-sfc)")
    if "water_cycle"      in plots:
        plot_water_cycle(ds, lat_name, lon_name, outdir)
    if "surface_pressure" in plots:
        plot_surface_pressure(ds, lat_name, lon_name, outdir)
    if "radiation"        in plots:
        plot_radiation_maps(ds, lat_name, lon_name, outdir)
    if "surface_energy"   in plots:
        plot_surface_energy_balance(ds, lat_name, lon_name, outdir)
    if "seasonal"         in plots:
        plot_seasonal_cycle(ds, lat_name, lon_name, outdir)
    if "ts_clim"          in plots:
        plot_ts_climatology(ds, lat_name, lon_name, outdir)
    if "mjo_lag_lon"     in plots:
        plot_mjo_lag_lon(ds, lat_name, lon_name, outdir)
    if "wk_spectrum"     in plots:
        plot_wk_spectrum(ds, lat_name, lon_name, outdir)
    if "mjo_composites"  in plots:
        plot_mjo_composites(ds, lat_name, lon_name, outdir)

    print(f"\nDone. All figures saved to {outdir}/")


if __name__ == "__main__":
    main()
