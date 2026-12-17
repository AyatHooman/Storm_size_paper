"""Read the radar rain over each gauge from the raw radar maps.

Output: inputs/Gauge/radar_pixels_over_gauges/radar_station_00.ftr to _28.ftr, with the scan time and the rain rate.

The station files of the original project (inputs/Gauge/radar_pixels_ftr) hold the mirrored pixel, with north and
east swapped, and their times are off on days with missing scans. As a check, this script also reads the mirrored
pixels and compares them with the original files on days without missing scans.

The maps take 50 GB on w40, so run this as a batch job with storage=gdata/w40.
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

MAPS = Path('/g/data/w40/ha4780/z5194283/data60/Data/Originaldata/SydneyRadar/Original/Original')
OLD = INPUTS / 'Gauge' / 'radar_pixels_ftr'
NEW = INPUTS / 'Gauge' / 'radar_pixels_over_gauges'
NORTH, EAST = (np.asarray(pd.read_pickle(PUBLISHED_PKL / f'{v}loc_list.pkl')).astype(int) for v in 'xy')


def read_day(path):
    """Scan times, and the rain over the gauges and at the mirrored pixels."""
    with xr.open_dataset(path) as maps:
        rain, times = maps.rainrate.values, maps.time.values
    return times, rain[:, NORTH, EAST], rain[:, EAST, NORTH]


if __name__ == '__main__':
    files = sorted(MAPS.glob('[12]*/03_*_RAINRATE.nc'))
    with Pool(int(os.getenv('PBS_NCPUS', 1))) as pool:
        days = pool.map(read_day, files, chunksize=8)
    times = pd.DatetimeIndex(np.concatenate([day[0] for day in days]), name='index')
    over, mirrored = (np.concatenate([day[k] for day in days]) for k in (1, 2))
    order = np.argsort(times, kind='stable')
    times, over, mirrored = times[order], over[order], mirrored[order]

    scans = pd.Series(np.arange(len(times)), times)
    rainy = same = 0
    for gauge in range(len(NORTH)):
        old = pd.read_feather(OLD / f'radar_station_{gauge:02d}.ftr')
        if len(old):
            old = old.set_index('index').iloc[:, 0]
            per_day = old.groupby(old.index.floor('D')).size()
            whole = per_day.index[per_day == scans.groupby(scans.index.floor('D')).size().reindex(per_day.index)]
            old = old[old.index.floor('D').isin(whole) & (old > 0).to_numpy()]
            match = times.get_indexer(old.index, method='bfill', tolerance=pd.Timedelta('9min'))
            rainy += len(old)
            same += np.isclose(old.to_numpy(), mirrored[match, gauge], atol=0.02)[match >= 0].sum()
    print(f'{len(files):,} days, {len(times):,} scans. On days without missing scans the mirrored pixels reproduce '
          f'{same:,} of {rainy:,} rainy values of the original files ({100 * same / rainy:.2f}%).')
    NEW.mkdir(exist_ok=True)
    for gauge in range(len(NORTH)):
        pd.DataFrame({'index': times, '0': over[:, gauge]}).to_feather(NEW / f'radar_station_{gauge:02d}.ftr')
    print(f'Wrote {len(NORTH)} files to {NEW}. Share of scans with a value: '
          f'{np.isfinite(over).mean(axis=0).round(2).tolist()}')
