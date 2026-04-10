# ACE2 / EAM Training Data Diagnostics

Quick diagnostic analysis of training data produced by the
[Ai2 Climate Emulator (ACE2)](https://github.com/ai2cm/ace), targeting
E3SM/EAM output written in ACE's canonical variable naming convention.

---

## Dataset Variables

| Group | Variables |
|---|---|
| Surface 2D | `TS`, `PS`, `LHFLX`, `SHFLX`, `ICEFRAC`, `LANDFRAC`, `OCNFRAC`, `PHIS` |
| Precipitation | `surface_precipitation_rate` |
| Radiation (down) | `SOLIN`, `FLDS`, `FSDS` |
| Radiation (up/TOA) | `FLUT`, `surface_upward_longwave_flux`, `surface_upward_shortwave_flux`, `top_of_atmos_upward_shortwave_flux` |
| Water budget | `total_water_path`, `tendency_of_total_water_path`, `tendency_of_total_water_path_due_to_advection` |
| Vertical temperature | `T_0` … `T_7` (level 0 = model top, level 7 = near-surface) |
| Vertical moisture | `specific_total_water_0` … `specific_total_water_7` |
| Vertical zonal wind | `U_0` … `U_7` |
| Vertical meridional wind | `V_0` … `V_7` |
| Hybrid-sigma coefficients | `bk_0` … `bk_8` |

---

## Analyses and Output Figures

### Climate Drift
| File | Description |
|---|---|
| `01_climate_drift.png` | Global-mean (cos-lat weighted) `TS` time series with a least-squares linear trend line annotated in K/century. A second panel shows the detrended anomaly. |

### TOA Energy Balance
| File | Description |
|---|---|
| `02_toa_energy_balance.png` | Global-mean RESTOM time series. RESTOM = `SOLIN − top_of_atmos_upward_shortwave_flux − FLUT`. A balanced atmosphere sits near 0 W/m². |
| `03_toa_restom_map.png` | Time-mean RESTOM spatial map (diverging colormap, symmetric about 0). |

### Precipitation
| File | Description |
|---|---|
| `05_precip_patterns.png` | Top panel: time-mean `surface_precipitation_rate` map. Bottom panel: zonal-mean precipitation profile with the ITCZ peak latitude annotated and the global mean printed. |

### Surface Temperature Variability
| File | Description |
|---|---|
| `09_ts_interannual_std.png` | Map of interannual `TS` standard deviation, computed by first taking annual means then taking the standard deviation across years. |
| `26_ts_climatology.png` | Simple time-mean `TS` map. |

### Seasonal Cycle
| File | Description |
|---|---|
| `25_seasonal_cycle.png` | Top: map of `TS` seasonal amplitude (maximum monthly climatology minus minimum). Bottom: lat × month heatmap of the zonal-mean `TS` seasonal anomaly (departure from annual mean). |

### Surface Pressure
| File | Description |
|---|---|
| `17_surface_pressure.png` | Left: time-mean `PS` map. Right: global-mean `PS` time series. |

### Radiation Budget
| File | Description |
|---|---|
| `18_radiation_maps.png` | 2 × 3 grid of time-mean maps for all available radiation components: `FSDS`, `FLDS`, `FLUT`, `top_of_atmos_upward_shortwave_flux`, `surface_upward_longwave_flux`, `surface_upward_shortwave_flux`. |

### Surface Energy Balance
| File | Description |
|---|---|
| `20_surface_energy_balance.png` | Time-mean maps of net surface energy balance (SW_down + LW_down − SW_up − LW_up − LHFLX − SHFLX), latent heat flux (`LHFLX`), and sensible heat flux (`SHFLX`). |

### Water Cycle
| File | Description |
|---|---|
| `11_water_cycle_total_water_path.png` | Left: time-mean `total_water_path` map. Right: global-mean `total_water_path` time series. |
| `12_water_tendency_maps.png` | Time-mean maps of `tendency_of_total_water_path` and `tendency_of_total_water_path_due_to_advection` (diverging colormap). |

### Vertical Structure — Temperature (`T_0`–`T_7`)
| File | Description |
|---|---|
| `13_vertical_temperature.png` | 2 × 4 panel — one subplot per level. Each shows the time-mean, zonal-mean temperature profile with T on the x-axis and latitude on the y-axis. |
| `14_T_zonal_overlay.png` | All 8 levels overlaid on one axis (latitude on x, K on y), with each level distinguished by color. |

### Vertical Structure — Specific Total Water (`specific_total_water_0`–`7`)
| File | Description |
|---|---|
| `15_vertical_moisture.png` | Same 2 × 4 panel layout as temperature, in kg/kg. |
| `16_specific_total_water_zonal_overlay.png` | All 8 moisture levels overlaid. |

### Vertical Structure — Zonal Wind (`U_0`–`U_7`)
| File | Description |
|---|---|
| `22a_zonal_wind.png` | Per-level zonal-mean panels (U on x, lat on y). |
| `22b_U_zonal_overlay.png` | All U levels overlaid (lat on x, m/s on y). |

### Vertical Structure — Meridional Wind (`V_0`–`V_7`)
| File | Description |
|---|---|
| `23a_meridional_wind.png` | Per-level zonal-mean panels (V on x, lat on y). |
| `23b_V_zonal_overlay.png` | All V levels overlaid (lat on x, m/s on y). |

---

## Usage

```bash
# All plots (default output directory: figs/)
python ace2_analysis.py path/to/data.nc

# Zarr store
python ace2_analysis.py path/to/data.zarr

# Custom output directory
python ace2_analysis.py path/to/data.nc --outdir my_figs

# Subset of plots
python ace2_analysis.py path/to/data.nc --plots drift toa precip vertical_T radiation
```

Available plot keys: `drift`, `toa`, `restom`, `precip`, `ts_std`,
`vertical_T`, `vertical_STW`, `vertical_U`, `vertical_V`, `water_cycle`,
`surface_pressure`, `radiation`, `surface_energy`, `seasonal`, `ts_clim`

---

## Dependencies

```bash
pip install xarray netCDF4 zarr matplotlib numpy pandas cftime
```

---

## Deploying to GitHub Pages (Olawaleclimate)

1. **Create a public repo** on your GitHub account (`Olawaleclimate`):
   ```
   Repository name: ace-diagnostics   (or any name you prefer)
   Visibility: Public
   ```

2. **Initialize and push** from this project folder:
   ```bash
   git init
   git add index.html ace2_analysis.py README.md figs/
   git commit -m "Initial ACE2 diagnostic viewer"
   git remote add origin https://github.com/Olawaleclimate/ace-diagnostics.git
   git branch -M main
   git push -u origin main
   ```

3. **Enable GitHub Pages** — in the repo settings:
   - *Settings → Pages → Source → Deploy from branch*
   - Branch: `main`, folder: `/ (root)`
   - Save. The viewer will be live at:
     `https://olawaleclimate.github.io/ace-diagnostics/`

4. **Update figures** — after running `ace2_analysis.py`, just push
   the updated `figs/` folder:
   ```bash
   git add figs/
   git commit -m "Update diagnostic figures"
   git push
   ```

> **Note**: The `figs/` directory must exist in the repo root alongside
> `index.html` for the viewer to display images. The HTML file shows
> graceful placeholders for any missing figures until they are generated.

---

## References

- [ACE2 paper](https://www.nature.com/articles/s41612-025-01090-0)
- [ACE GitHub repository](https://github.com/ai2cm/ace)
- [ACE2-ERA5 model checkpoint](https://huggingface.co/allenai/ACE2-ERA5)
- [Diagnostic style reference (SamudrACE piControl)](https://mahf708.github.io/share/v3LRpiControlSamudrACE/)
- [EAM FME output verification reference](https://mahf708.github.io/share/fme_output_eam/)
