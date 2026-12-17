"""Read the tracked hourly radar maps once and note two things the object tables do not hold.

Output in inputs/hourly_06_maps:
  edge_objects.ftr    datetime, label         objects that reach the edge of the radar view in that hour
  gauge_objects.ftr   datetime, st0 ... st28  label of the object over each gauge, 0 where there is none

The maps take 363 GB on w40, so run this through rebuild_tables.pbs.sh.
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.config import INPUTS, PUBLISHED_PKL

SOURCE = Path('/g/data/w40/ha4780/z5194283/Sydney_hourly_convolved_maps_tracked')
OUTPUT = INPUTS / 'hourly_06_maps'
NORTH, EAST = (np.asarray(pd.read_pickle(PUBLISHED_PKL / f'{v}loc_list.pkl')).astype(int) for v in 'xy')
# The radar sees 150 km around the centre pixel. The last kilometre counts as the edge.
rows, columns = np.mgrid[:301, :301]
EDGE = np.hypot(rows - 150, columns - 150) >= 149


def read_file(path):
    edge, gauges = [], []
    with xr.open_dataset(path) as maps:
        times = pd.DatetimeIndex(maps.time.values)
        for start in range(0, len(times), 200):
            labels = np.nan_to_num(maps.fcst_object_id[start:start + 200].values).astype('int64')
            hours = times[start:start + 200]
            for hour, field in zip(hours, labels):
                edge += [(hour, label) for label in np.unique(field[EDGE]) if label > 0]
            gauges.append(pd.DataFrame(labels[:, NORTH, EAST].clip(0), index=hours))
    return edge, pd.concat(gauges)


if __name__ == '__main__':
    files = sorted(SOURCE.glob('*.nc'))
    with Pool(int(os.getenv('PBS_NCPUS', 1))) as pool:
        edge, gauges = zip(*pool.map(read_file, files, chunksize=1))
    OUTPUT.mkdir(exist_ok=True)
    edge = pd.DataFrame(sum(edge, []), columns=['datetime', 'label']).drop_duplicates()
    edge.reset_index(drop=True).to_feather(OUTPUT / 'edge_objects.ftr')
    gauges = pd.concat(gauges)
    gauges = gauges[~gauges.index.duplicated()].add_prefix('st').rename_axis('datetime').reset_index()
    gauges.to_feather(OUTPUT / 'gauge_objects.ftr')
    print(f'{len(files)} files, {len(gauges):,} hours, {len(edge):,} object-hours at the edge')
