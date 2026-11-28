# GRACE–GNSS Hydrogeodesy

A research prototype for regional terrestrial water storage analysis, GNSS station screening and experimental elastic loading calculations. The Rhine basin is the example study region.

## Saved results

The repository includes nine original dashboard screenshots and archived processed CSV files for the Rhine case study. No new scientific results were generated for this release.

![Water storage time series](results/grace_tws.png)

![GNSS station screening](results/gnss_screening.png)

![Elastic loading at a selected point](results/elastic_loading_point.png)

See [all result figures and limitations](results/README.md) and [archived CSV outputs](outputs/73f5e05d0bc7/). The original raw satellite data are not included. Verify source data redistribution permissions before publishing the derived datasets and boundary files.

## Run the application

Use a clean Python environment (Python 3.11 or 3.12 recommended). From the repository directory:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, the supplied `launch.py` and `start.ps1` provide environment-specific startup helpers. The full application requires original data downloads; the saved results can be viewed directly on GitHub without running it.

## Data and methods

- CSR GRACE/GRACE-FO RL06.3 mascons for equivalent water height.
- Nevada Geodetic Laboratory GNSS position series for observed displacement.
- HydroBASINS for the study region; optional Sentinel-2 optical analysis.
- Experimental spherical elastic loading using PREM load Love numbers.

See [methodology and validation plan](docs/methodology.md) for detailed assumptions, processing steps and data sources.

## Tests and limitations

```bash
python -m unittest test_science test_network -v
```

Synthetic unit tests check selected loading and GNSS quality-control calculations. They do not establish independent scientific accuracy. The full live dashboard and data downloads require local testing. The archived TWS–GNSS association is exploratory and not a quantitative validation of elastic displacement predictions.

