# Additional analyses

Extra analyses for "How do storm sizes change with temperature?", centred on Figures 4 and 7.
The code reads the paper's tables in `/g/data/er4/ha4780/Data/Scalling_paper` and writes only inside this folder.

```bash
module use /g/data/xp65/public/modules
module load conda/analysis3-26.10
unset PYTHONPATH
python run_all.py
```

Stage 1 takes about one minute and runs on a login node. The random seed is fixed, so the numbers repeat exactly.

| File or folder | Content |
|---|---|
| `run_all.py` | Master script. |
| `stage1.py` | Analyses 1 to 3 and their figures. |
| `shared.py` | Event samples, storm systems, regression and bootstrap. |
| `data/` | Common events with both size metrics, both temperatures and the storm-system number. |
| `results/` | All numbers as CSV. |
| `figures/` | Figures as PDF and PNG (600 dpi). |
| `report_stage1.md` | Results and interpretation of Stage 1. |

Stage 2 (Analyses 4 to 7) has not been started.
