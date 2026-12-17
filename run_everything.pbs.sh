#!/bin/bash
# Rebuild the corrected tables from the raw inputs and make all figures, in one job.
#   qsub run_everything.pbs.sh
#   qsub -v ONE_GAUGE_PER_SITE=1 run_everything.pbs.sh        (gauges within 3 km count as one station)
#PBS -P er4
#PBS -q normal
#PBS -l ncpus=8
#PBS -l mem=32G
#PBS -l walltime=01:00:00
#PBS -l storage=gdata/er4+gdata/w40+gdata/xp65
#PBS -j oe
#PBS -N scalling_all
#PBS -o /g/data/er4/ha4780/CODE/Scalling_paper/logs/
set -euo pipefail
module use /g/data/xp65/public/modules
module load conda/analysis3-26.10
unset PYTHONPATH
cd /g/data/er4/ha4780/CODE/Scalling_paper
# Reading the radar maps is needed only once.
INPUTS=/g/data/er4/ha4780/Data/Scalling_paper/inputs
[ -d "$INPUTS/Gauge/radar_pixels_over_gauges" ] || python tools/extract_station_rain.py
[ -f "$INPUTS/hourly_06_maps/gauge_objects.ftr" ] || python tools/extract_hourly_objects.py
python -m preprocessing.rebuild --overwrite
bash run_paper_figures.pbs.sh
