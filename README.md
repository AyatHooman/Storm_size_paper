# Storm size scaling paper

Code for the figures of "How do storm sizes change with temperature?".
It covers the analysis up to the manuscript and leaves out the later ERA5, detrending and t-SNE work,
which stays in `/g/data/v46/ha4780/Scalling_paper`.

- Code: `/g/data/er4/ha4780/CODE/Scalling_paper`
- Data: `/g/data/er4/ha4780/Data/Scalling_paper`

## Make the figures

In VS Code, open `Paper_Figures.ipynb`, choose the `analysis3-26.10 (xp65)` kernel and run all cells.
A batch job does the same:

```bash
cd /g/data/er4/ha4780/CODE/Scalling_paper
qsub run_paper_figures.pbs.sh
```

The job rebuilds the event tables, runs the notebook and stores the output in the notebook.
It takes about a minute and costs under 1 SU.
The figures go to `figures/` and the log to `logs/`. `figures_comparison/` shows each published figure next to the new one.
The last notebook cell lists the published and the corrected values side by side.

| Figure | File | Data it reads |
|---|---|---|
| 1 | `AWS-map.png` | station coordinates, topography |
| 2 | `wasko-rep.png` | `pairs_list_*_matched.pkl` |
| 3 | `lochbihler-rep.png` | `storm_snapshots_Tdew_3hr.pkl` |
| 4 | `common.png` | `corrected_events` |
| 5 | `common_props.png` | `corrected_events` |
| 6 | `area_range.png` | `corrected_events` |
| 7 | `cases.png` | `corrected_events`, two radar hours |

## Code

| File | Purpose |
|---|---|
| `Paper_Figures.ipynb` | Makes the seven figures. |
| `build_common_events.py` | Makes the event tables for Figures 4 to 7 from the corrected tables. |
| `run_paper_figures.pbs.sh` | Runs the two files above as a batch job. |
| `preprocessing/config.py` | All data paths and the settings that affect the results. |
| `preprocessing/data_loader.py` | Reads the inputs. It also keeps the functions of the 2024 notebook. |
| `preprocessing/rebuild.py` | Builds the corrected tables: rain events, storms and their temperatures. |
| `run_everything.pbs.sh` | Rebuilds the corrected tables and makes all figures in one batch job. |
| `tools/extract_station_rain.py` | Reads the radar rain over each gauge from the raw radar maps. |
| `tools/extract_hourly_objects.py` | Finds the storms at the radar edge and the storm over each gauge. |
| `tools/extract_case_maps.py` | Cut the two Figure 7 hours out of the tracked radar maps. Already run. |

To use another data location, set `SCALLING_DATA_DIR` before starting Python.

## Data

| Folder | Content |
|---|---|
| `inputs/` | Gauge records, radar pixel series, radar objects, topography and map outlines. |
| `corrected_pkl_files/` | Tables rebuilt with the corrections below. The figures read these. |
| `original_pkl_files/` | Tables saved from the 2024 notebook, behind the published figures. |
| `intermediate_pkl_files/` | The same tables as regenerated in October 2025. Not used by the figures. |
| `corrected_events/` | Event tables for Figures 4 to 7, made by `build_common_events.py`. |
| `paper_events/` | The same tables behind the published figures. |
| `source_manifest.tsv` | Where each file came from. |

## Corrections to the published analysis

The first commit of this repository reproduces the published figures. Later versions correct these errors.

Gauges and radar pixels:

1. **Gauge files** were read in an unsorted order, so 27 of 29 records had another station's coordinates. With the right
   order, mean temperature and station height correlate at -0.97, against -0.23 before.
2. **Radar rain over the gauges (Figure 2)** came from the mirrored pixel, with north and east swapped, and its times were
   off on days with missing scans. It is now read again from the raw radar maps. The correlation with the gauges rises to 0.81.
   Figures 4 to 7 use another set of files, which hold the right pixels.
3. **Hourly radar rain (Figure 2)** left out every hour in which more than 20% of the scans were dry. Dry scans now count as
   zero, as for the gauges.
4. **Gauge 068228 (Bellambi)** was in the data twice, as records 5 and 20. The repeat no longer counts as a station.

Storms:

5. **Figure 3** left out the storms that stay inside the radar view and kept those that touch its edge or are connected to
   a storm that does. It now does the opposite, as the paper describes.
   It also read the storm lists of seasons 0 and 3 the wrong way round.
6. **Storms at the radar edge** stayed in the hourly tables. They are now left out in the hours when they touch the edge.
7. **Storm-to-gauge distances** compared east-west storm positions with north-south gauge positions. The axes now match.
8. **Station 0** never supplied a storm temperature. It now does.
9. **Storm temperatures (Figures 4 to 7)** were averaged over the hours with storms only. They are now 24-hour means, as for
   the point events.
10. **Dew points for Figure 3** were missing unless another storm was present three hours earlier. They are now always read.

Events and figures:

11. **Simultaneous rain fields** were merged column by column. Each hour now keeps one whole field, the one with the largest RE.
12. **Common events** used the largest storm in the radar view. They now use the storm over the central station in that hour.
13. **Figure 3(b)** kept the warmest storms for their intensity, in all seasons. It now keeps the most intense storms for their
    dew point, in spring and summer.
14. **Figure 4** used the logarithm of the square root of RE, which halved the point-based slopes. It now uses ln(RE). Bars
    count as significant up to p = 0.05, not 0.06.
15. **Figure 5** had its two row labels swapped, and ranked each set against the storms of the other temperature.
16. **Figure 6** takes its size classes from area percentiles. Their limits are now about 440 and 3,270 km2, not 700 and 15,000.

Not changed:

- Gauges within 3 km of each other count as separate stations (1, 6, 12, 13 and 14 at Nowra; 3 and 10 at Port Kembla).
  To count them as one, submit a batch job with `qsub -v ONE_GAUGE_PER_SITE=1`. Its tables and figures go to folders that
  end in `_one_gauge_per_site`. No conclusion changes.
- The maps in Figures 1 and 7 show 22 stations, as published. Six other sites in the analysis are not on them.

## Rebuilding the tables from the raw inputs

```bash
qsub run_everything.pbs.sh
```

This rebuilds the tables that the figures use and then makes the figures, in one job of about three minutes.

The first run also reads the radar maps on w40 (413 GB) and saves what it needs in `inputs/Gauge/radar_pixels_over_gauges/`
and `inputs/hourly_06_maps/`.
