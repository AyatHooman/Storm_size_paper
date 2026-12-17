"""Note which hourly storms touch the edge of the radar view and which storm lies over each gauge.

Output in inputs/hourly_06_maps:
  edge_objects.ftr    datetime, label         storms that touch the edge in that hour, as flagged by the storm tracking
  gauge_objects.ftr   datetime, st0 ... st28  label of the storm over each gauge, 0 where there is none

The second file needs the tracked hourly maps (363 GB on w40), so run this through run_everything.pbs.sh.
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.config import INPUTS, PUBLISHED_PKL

MAPS = Path('/g/data/w40/ha4780/z5194283/Sydney_hourly_convolved_maps_tracked')
STORMS = Path('/g/data/w40/ha4780/z5194283/Sydney_thunderstom_hourly_properties')
OUTPUT = INPUTS / 'hourly_06_maps'
NORTH, EAST = (np.asarray(pd.read_pickle(PUBLISHED_PKL / f'{v}loc_list.pkl')).astype(int) for v in 'xy')


def edge_objects():
    """Collect the flags that the storm tracking stored for the four seasons."""
    def read(name, season):
        with Dataset(STORMS / f'{name}{season}.nc') as file:
            return np.asarray(file.variables['Area'][:]).ravel()    # all these files call their variable Area

    parts = []
    for season in range(4):
        touching = read('obj_touched_list', season) > 0
        minutes = read('obj_dates_list', season)[touching].astype(float)
        parts.append(pd.DataFrame({'datetime': pd.Timestamp('1990-01-01') + pd.to_timedelta(minutes, unit='min'),
                                   'label': read('obj_label_list', season)[touching].astype('int64')}))
    return pd.concat(parts).drop_duplicates().reset_index(drop=True)


def labels_over_gauges(path):
    parts = []
    with xr.open_dataset(path) as maps:
        times = pd.DatetimeIndex(maps.time.values)
        for start in range(0, len(times), 200):
            labels = np.nan_to_num(maps.fcst_object_id[start:start + 200].values).astype('int64')
            parts.append(pd.DataFrame(labels[:, NORTH, EAST].clip(0), index=times[start:start + 200]))
    return pd.concat(parts)


if __name__ == '__main__':
    OUTPUT.mkdir(exist_ok=True)
    edge = edge_objects()
    edge.to_feather(OUTPUT / 'edge_objects.ftr')
    print(f'{len(edge):,} storm hours at the edge of the radar view')
    files = sorted(MAPS.glob('*.nc'))
    with Pool(int(os.getenv('PBS_NCPUS', 1))) as pool:
        gauges = pd.concat(pool.map(labels_over_gauges, files, chunksize=1))
    gauges = gauges[~gauges.index.duplicated()].add_prefix('st').rename_axis('datetime').reset_index()
    gauges.to_feather(OUTPUT / 'gauge_objects.ftr')
    print(f'{len(files)} map files, {len(gauges):,} hours')
