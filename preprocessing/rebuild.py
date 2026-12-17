"""Build the corrected tables that the figures use.

    python -m preprocessing.rebuild            (run_everything.pbs.sh does this as a batch job)

Each gauge record is read once, in separate processes, and reduced to what the analysis needs: hourly rain,
24-hour mean temperatures, and the dew point three hours before each storm snapshot.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd

from . import data_loader as loader
from .config import LEFT_OUT, PAPER_PKL, get_data_paths

FIELD_RADIUS = 60   # km from the central gauge
MIN_GAUGES = 5      # gauges with rain in a field, the central one included
DRY_HOURS = 5       # a longer gap without rain starts a new event
VARIABLES = ('Tair', 'Tdew')


def read_gauge(station, snapshot_times):
    """Hourly rain, 24-hour mean temperatures and dew points for the storm snapshots at one gauge."""
    record = pd.read_feather(get_data_paths()['feather_files_dir'] / f'Data_{station:02d}.ftr',
                             columns=['DateTime', 'Precipitation', 'Quality', *VARIABLES]).set_index('DateTime')
    rain = loader.create_gauge_data_precip([record], [0])[0]

    # Mean of all values from 12 hours before to 12 hours after each hour.
    hours = pd.date_range(record.index[0].ceil('h'), record.index[-1], freq='h')
    half_day = pd.Timedelta('12h')
    means = {}
    for variable in VARIABLES:
        values = record[variable].dropna()
        total = np.concatenate([[0.0], np.cumsum(values.to_numpy(float))])
        first = values.index.searchsorted(hours - half_day, side='right')
        last = values.index.searchsorted(hours + half_day, side='left')
        means[variable] = pd.Series((total[last] - total[first]) / np.maximum(last - first, 1), hours).where(last > first)

    # Dew point three hours before each snapshot, averaged over one scan of the radar: 10 minutes, then 6 minutes.
    dew = record.Tdew.dropna()
    scan = dew.index.floor('10min').where(dew.index < pd.Timestamp('2012-12-10 00:06'), dew.index.floor('6min'))
    dew = dew.groupby(scan).mean()
    early = [pd.Series(dew.reindex(times - pd.Timedelta('3h')).to_numpy(), times) for times in snapshot_times]
    return rain, means, early


def read_radar(station):
    """Hourly radar rain over one gauge. Rates below 0.1 mm/h count as dry. An hour needs 80% of its scans."""
    scans = pd.read_feather(f"{get_data_paths()['radar_pixels_base']}{station:02d}.ftr").set_index('index')['0'].astype(float)
    scans = scans[~scans.index.floor('D').isin(pd.to_datetime(loader.load_clutter_dates()))]
    hours = scans.mask(scans < 0.1, 0).resample('h').agg(['mean', 'count', 'size'])
    return hours['mean'][(hours['count'] > 0) & (hours['count'] >= 0.8 * hours['size'])]


def point_events(rain, means, x, y):
    """Find the peak hour of each rain event at each gauge and keep it where it gives a valid rain field.

    A valid field has rain at five or more gauges within 60 km, with the most at the central gauge. Its size is the
    effective radius RE, the mean distance from the central gauge weighted by rain. Returns one table per gauge.
    """
    fields = pd.DataFrame({gauge: series for gauge, series in enumerate(rain) if len(series)})
    distance = np.hypot(np.subtract.outer(x, x), np.subtract.outer(y, y))
    tables = {variable: [] for variable in VARIABLES}
    for centre in range(len(rain)):
        if centre not in fields:
            for table in tables.values():
                table.append([])
            continue
        wet = fields[centre][fields[centre] > 0]
        event = (wet.index.to_series().diff() > pd.Timedelta(hours=DRY_HOURS + 1)).cumsum()
        peaks = wet.groupby(event.to_numpy()).idxmax()
        near = [gauge for gauge in fields if distance[centre, gauge] <= FIELD_RADIUS]
        field = fields.loc[peaks, near].fillna(0)
        field = field[((field > 0).sum(axis=1) >= MIN_GAUGES) & (field[centre] == field.max(axis=1))]
        events = pd.DataFrame({'max_precip': field[centre], 'RE': field @ distance[centre, near] / field.sum(axis=1)})
        events.index.name = 'DateTime'
        for variable, table in tables.items():
            table.append(events.assign(temp=means[centre][variable].reindex(events.index)))
    return tables


def nearest_temperature(storms, temperatures, x, y):
    """Distance to the nearest gauge that has a temperature, and that temperature. Temperatures: storm by gauge."""
    # Centroid_X counts pixels eastward, as yloc does. Centroid_Y counts them northward, as xloc does.
    distance = np.hypot(np.subtract.outer(storms.Centroid_X.to_numpy(float), y),
                        np.subtract.outer(storms.Centroid_Y.to_numpy(float), x))
    distance[np.isnan(temperatures)] = np.inf
    nearest = distance.argmin(axis=1)
    row = np.arange(len(storms))
    distance = distance[row, nearest]
    return np.where(np.isfinite(distance), distance, np.nan), temperatures[row, nearest]


def at_peak(storms):
    """Keep each storm at the time of its highest rain intensity."""
    storms = storms.rename_axis('DateTime').reset_index()
    return storms.loc[storms.groupby('label').Ismax.idxmax()]


def rebuild(output_dir=PAPER_PKL, overwrite=False, workers=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    start = time.time()

    def save(name, value):
        target = output_dir / f'{name}.pkl'
        if target.exists() and not overwrite:
            raise FileExistsError(f'{target} already exists. Choose a fresh directory or use --overwrite.')
        pd.to_pickle(value, target.with_suffix('.tmp'), compression=None)
        target.with_suffix('.tmp').replace(target)
        print(f'{time.time() - start:5.0f} s  {name}', flush=True)

    stations, lat, lon = loader.load_aws_station_info()
    _, _, selected = loader.get_selected_station_variables(stations, lat, lon)
    sample, _, _, x, y = loader.find_radar_pixel_locations(lat, lon, selected)
    sample.close()
    for name, value in (('st_lat', lat), ('st_lon', lon), ('xloc_list', x), ('yloc_list', y), ('selected_stations', selected)):
        save(name, value)
    x, y = np.asarray(x, float), np.asarray(y, float)

    # Storm snapshots that last three scans or more, for Figure 3. The listed storms stay inside the radar view.
    snapshots = []
    for season, inside in zip(loader.load_radar_data_obj(), loader.load_storms_inside_view()):
        season = season[season.label.isin(inside)]
        snapshots.append(at_peak(season[season.groupby('label').label.transform('size') >= 3]))

    times = [pd.DatetimeIndex(season.DateTime.unique()) for season in snapshots]
    with ProcessPoolExecutor(workers or int(os.getenv('PBS_NCPUS', 4))) as pool:
        rain, means, early = map(list, zip(*pool.map(read_gauge, range(len(selected)), repeat(times))))
        radar = list(pool.map(read_radar, range(len(selected))))
    masked = loader.create_radar_data_precip_masked_simple(selected, x, y, use_th01=False)
    for gauge in LEFT_OUT:
        rain[gauge] = radar[gauge] = masked[gauge] = []
    print(f'{time.time() - start:5.0f} s  gauge and radar records read', flush=True)

    for season, storms in enumerate(snapshots):
        dew = pd.DataFrame({gauge: parts[season] for gauge, parts in enumerate(early)}).reindex(storms.DateTime).to_numpy()
        storms['d_match'], storms['t_match'] = nearest_temperature(storms, dew, x, y)
    save('storm_snapshots_Tdew_3hr', snapshots)

    # Point events from the gauges, from the radar over the gauges, and from the storms that the radar detects.
    radar, gauge = loader.create_matched_data_original_logic(radar, rain)
    for series, name in ((gauge, 'gauge_{}_matched'), (radar, 'radar_{}_matched'), (masked, 'radar_{}_masked')):
        for variable, events in point_events(series, means, x, y).items():
            save('pairs_list_' + name.format(variable), events)

    # Hourly storms at their peak hour.
    hourly = loader.load_radar_data_obj_hr_all_06mmhr()
    for variable in VARIABLES:
        table = pd.DataFrame({gauge: mean[variable] for gauge, mean in enumerate(means)})
        save(f'{variable}_24h_mean', table)
        seasons = []
        for storms in map(at_peak, hourly):
            storms['d_match'], storms['t_match'] = nearest_temperature(
                storms, table.reindex(storms.DateTime).to_numpy(), x, y)
            seasons.append(storms[(storms.Iave > 0) & (storms.d_match < 60)].set_index('DateTime'))
        save(f'Radar_data_obj_3d_matched_hr_all_06mmhr_{variable}', seasons)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=PAPER_PKL, help='Directory for the tables.')
    parser.add_argument('--overwrite', action='store_true', help='Replace existing tables.')
    parser.add_argument('--workers', type=int, help='Number of processes. Default: the cores of the batch job.')
    args = parser.parse_args()
    rebuild(args.output_dir, args.overwrite, args.workers)
