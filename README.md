# Storm size scaling paper

Code for the figures of "How do storm sizes change with temperature?".
It covers the analysis up to the manuscript and leaves out the later ERA5, detrending and t-SNE work,
which stays in `/g/data/v46/ha4780/Scalling_paper`.

- Code: `/g/data/er4/ha4780/CODE/Scalling_paper`
- Data: `/g/data/er4/ha4780/Data/Scalling_paper`

## Make the figures

In VS Code, open `Paper_Figures.ipynb`, choose the `analysis3-26.10 (xp65)` kernel and run all cells.
Figure 3 needs about 5 GB of memory and a login node allows 4 GB, so use an ARE session or the batch job:

```bash
cd /g/data/er4/ha4780/CODE/Scalling_paper
qsub run_paper_figures.pbs.sh
```

The job rebuilds the event tables, runs the notebook and stores the output in the notebook.
It takes about two minutes and costs under 1 SU.
The figures go to `figures/` and the log to `logs/`.
The last notebook cell lists the published and the corrected values side by side.

| Figure | File | Data it reads |
|---|---|---|
| 1 | `AWS-map.png` | station coordinates, topography |
| 2 | `wasko-rep.png` | `pairs_list_*_matched.pkl` |
| 3 | `lochbihler-rep.png` | snapshot radar objects, `Guage_data_macthed_Tdew_3hr.pkl` |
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
| `preprocessing/data_loader.py` | Reads the inputs and builds the gauge, radar and object tables. |
| `preprocessing/rebuild.py` | Rebuilds the intermediate tables from the raw inputs. |
| `rebuild_tables.pbs.sh` | Rebuilds the corrected tables as a batch job. |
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

The two table sets differ only in the storm temperatures, for the reason given in the first point below.

## Corrections to the published analysis

The first commit of this repository reproduces the published figures. Later versions correct these errors:

1. **Figure 4** used the logarithm of the square root of RE, which halved the point-based slopes. It now uses ln(RE).
2. **Gauge files** were read in an unsorted order, so 27 of 29 records had another station's coordinates. With the right
   order, mean temperature and station height correlate at -0.97, against -0.23 before.
3. **Station 0** never supplied a storm temperature. All 29 stations are now matched.
4. **Simultaneous rain fields** were merged column by column. Each hour now keeps one whole field, the one with the largest RE.
5. **Figure 3** read the boundary-storm lists of seasons 0 and 3 the wrong way round.
6. **Storms at the radar edge** stayed in the hourly tables. They are now left out in the hours when they reach the edge.
7. **Common events** used the largest storm in the radar view. They now use the storm over the central station in that hour.
8. **Storm-to-gauge distances** compared east-west storm positions with north-south gauge positions. The axes now match.

Not changed yet:

- Figure 5: the two row labels are swapped, and each set is ranked against the storms of the other temperature.
- Figure 3(b): the quantile regression selects the warmest storms for their intensity, not the most intense for their
  temperature. The title says warm season, but the panel uses all seasons.
- Figure 4: bars count as significant up to p = 0.06.
- Gauges at the same site (1, 6, 12, 13, 14 at Nowra; 3 and 10; 5 and 20) count as separate stations.

## Rebuilding the tables from the raw inputs

```bash
qsub rebuild_tables.pbs.sh
qsub run_paper_figures.pbs.sh      # after the first job has finished
```

The first run also reads the hourly radar maps on w40 (363 GB) and saves what it needs in `inputs/hourly_06_maps/`.
