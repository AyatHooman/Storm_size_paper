#!/bin/bash
# Run Paper_Figures.ipynb from top to bottom and keep its output in the notebook.
#   qsub run_paper_figures.pbs.sh
#   qsub -v ONE_GAUGE_PER_SITE=1 run_paper_figures.pbs.sh     (gauges within 3 km count as one station)
# The figures are written to figures/ and the log to logs/.
#PBS -P er4
#PBS -q normal
#PBS -l ncpus=1
#PBS -l mem=8G
#PBS -l walltime=00:30:00
#PBS -l storage=gdata/er4+gdata/xp65
#PBS -j oe
#PBS -N scalling_figures
#PBS -o /g/data/er4/ha4780/CODE/Scalling_paper/logs/

set -euo pipefail
module use /g/data/xp65/public/modules
module load conda/analysis3-26.10
# A PYTHONPATH from the login profile can shadow packages of the environment.
unset PYTHONPATH

cd /g/data/er4/ha4780/CODE/Scalling_paper
python build_common_events.py --overwrite
# The second version keeps its own copy of the notebook next to its figures.
[ -z "${ONE_GAUGE_PER_SITE:-}" ] && OUTPUT="--inplace" || OUTPUT="--output-dir=figures_one_gauge_per_site"
jupyter nbconvert --to notebook --execute "$OUTPUT" \
    --ExecutePreprocessor.timeout=-1 \
    --ExecutePreprocessor.kernel_name=analysis3-26.10 \
    Paper_Figures.ipynb
