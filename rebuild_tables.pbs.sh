#!/bin/bash
# Rebuild the corrected tables from the raw inputs.
#   qsub rebuild_tables.pbs.sh
#PBS -P er4
#PBS -q normal
#PBS -l ncpus=16
#PBS -l mem=64G
#PBS -l walltime=02:00:00
#PBS -l storage=gdata/er4+gdata/w40+gdata/xp65
#PBS -j oe
#PBS -N scalling_rebuild
#PBS -o /g/data/er4/ha4780/CODE/Scalling_paper/logs/
set -euo pipefail
module use /g/data/xp65/public/modules
module load conda/analysis3-26.10
unset PYTHONPATH
cd /g/data/er4/ha4780/CODE/Scalling_paper
# Reading the radar maps is needed only once.
MAPS=/g/data/er4/ha4780/Data/Scalling_paper/inputs/hourly_06_maps/gauge_objects.ftr
[ -f "$MAPS" ] || python tools/extract_hourly_objects.py
python -m preprocessing.rebuild --overwrite
