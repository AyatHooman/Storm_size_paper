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
The last notebook cell compares the sample sizes and slopes printed on the figures with the published ones.

| Figure | File | Data it reads |
|---|---|---|
| 1 | `AWS-map.png` | station coordinates, topography |
| 2 | `wasko-rep.png` | `pairs_list_*_matched.pkl` |
| 3 | `lochbihler-rep.png` | snapshot radar objects, `Guage_data_macthed_Tdew_3hr.pkl` |
| 4 | `common.png` | `paper_events` |
| 5 | `common_props.png` | `paper_events` |
| 6 | `area_range.png` | `paper_events` |
| 7 | `cases.png` | `paper_events`, two radar hours |

## Code

| File | Purpose |
|---|---|
| `Paper_Figures.ipynb` | Makes the seven figures. |
| `build_common_events.py` | Makes the event tables for Figures 4 to 7 from the saved 2024 tables. |
| `run_paper_figures.pbs.sh` | Runs the two files above as a batch job. |
| `preprocessing/config.py` | All data paths and the settings that affect the results. |
| `preprocessing/data_loader.py` | Reads the inputs and builds the gauge, radar and object tables. |
| `preprocessing/rebuild.py` | Rebuilds the intermediate tables from the raw inputs. |
| `tools/extract_case_maps.py` | Cut the two Figure 7 hours out of the tracked radar maps. Already run. |

To use another data location, set `SCALLING_DATA_DIR` before starting Python.

## Data

| Folder | Content |
|---|---|
| `inputs/` | Gauge records, radar pixel series, radar objects, topography and map outlines. |
| `original_pkl_files/` | Tables saved from the 2024 notebook. The figures read these. |
| `intermediate_pkl_files/` | The same tables as regenerated in October 2025. Not used by the figures. |
| `paper_events/` | Event tables for Figures 4 to 7, made by `build_common_events.py`. |
| `source_manifest.tsv` | Where each file came from. |

The two table sets differ only in the storm temperatures, for the reason given in the first point below.

## Things to know about the published results

The figure code reproduces the manuscript, including three behaviours of the 2024 analysis that are worth checking.

1. **Station 0 never supplies a storm temperature.** A column rename in the 2024 code starts at station 1,
   so about 3% of storm objects have no matched temperature. The October 2025 code matched all 29 stations.
   `MATCH_STATION_0` in `preprocessing/config.py` switches between the two. With all stations matched,
   the sample sizes of Figure 4(a) change from 8291 and 8117 to 8519 and 8347, and the Object-Tair slope
   changes from -0.21 %/deg (p = 0.24) to -0.37 %/deg (p = 0.03).
2. **Gauge files are loaded in a shuffled order.** The 2024 code listed `Data_00.ftr` to `Data_28.ftr`
   without sorting, so the gauge record at each list position belongs to a different station than the
   coordinates and radar pixel at that position. `GAUGE_FILE_ORDER` keeps the order of the saved tables.
   The evidence is the first and last dates of the records, which match the opening years of the stations
   by file number and not by list position.
3. **Figure 5 row labels are swapped.** The top row, labelled "Surface air temperature", shows the events
   matched with dew point, and the bottom row the events matched with air temperature.

Figure 3 removes storms that touch the radar boundary. `CONNECTED_FILE_ORDER` keeps the file order of the
saved run, in which the files for seasons 0 and 3 are exchanged, so boundary storms are removed only in
seasons 1 and 2.

## Rebuilding the tables from the raw inputs

```bash
python -m preprocessing.rebuild --output-dir /scratch/er4/$USER/scalling_rebuild
```

The stages are `precipitation`, `pairs`, `temperatures` and `objects`. Each one reads the output of the
previous stage from the output folder. The full run takes about 25 minutes, uses 46 GB of memory and
costs about 13 SU, so it needs a batch job with 64 GB.

The figures do not need this step, because they read the saved 2024 tables. It was run once in
December 2026 to check the code: of the 45 rebuilt tables that have a counterpart in
`original_pkl_files/`, 44 hold the same values and one differs in a single storm.
In `Radar_data_obj_3d_matched_hr_all_01mmhr_Tair.pkl` the 2024 file stores station distances
with 32-bit precision, so one storm of about 255,000 that lies equally far from two stations takes its
temperature from the other station. `loch_list`, `wasko_list` and `loch_wasko_list` are not part of the
rebuild; `build_common_events.py` makes them.
