"""Rebuild the paper's radar and point event tables for Figures 4–7.

Adapted from the 2024 Scalling_new.ipynb cells 134, 149–152, 160,
166–167 and 175 (zero-based). All output lists use [Tdew, Tair].
The manuscript notebook used [Tair, Tdew] for rad_all only. Its Figure 5
percentile reference populations are reproduced explicitly below.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from preprocessing.config import PAPER_EVENTS, PAPER_PKL

TEMPERATURES = ("Tdew", "Tair")
TABLES = ("rad_all", "loch_list", "wasko_list", "wasko_list_unique_date", "loch_wasko_list")


def percentile_rank(reference, values):
    """Vectorized scipy.stats.percentileofscore(kind='rank'), including ties."""
    sample = np.sort(np.asarray(reference))
    scores = np.asarray(values)
    if not len(sample) or pd.isna(sample).any():
        return np.full(scores.shape, np.nan)
    left = np.searchsorted(sample, scores, side="left")
    right = np.searchsorted(sample, scores, side="right")
    ranks = (left + right + (right > left)) * (50.0 / len(sample))
    return np.where(pd.isna(scores), np.nan, ranks)


def object_tables(source, temperature):
    seasons = pd.read_pickle(source / f"Radar_data_obj_3d_matched_hr_all_06mmhr_{temperature}.pkl")
    if len(seasons) != 4:
        raise ValueError(f"Expected four seasons for {temperature}, got {len(seasons)}")
    # The station distances and temperatures have already been matched.
    station_columns = [f"{prefix}{i}" for i in range(29) for prefix in ("D", "T")]
    objects = pd.concat([season.drop(columns=station_columns).reset_index() for season in seasons])
    all_objects = objects.reset_index(drop=True)
    # Cell 134 filters the all-object dew-point population only. The common
    # events are matched from the full seasonal data in cell 149.
    if temperature == "Tdew":
        all_objects = all_objects.loc[all_objects.t_match > -20].copy()
    for column in ("area", "Ismax"):
        all_objects[f"{column}_percentile"] = percentile_rank(all_objects[column], all_objects[column])
    # SON=0, DJF=1, MAM=2, JJA=3.
    all_objects["season"] = (all_objects.DateTime.dt.month % 12 // 3 + 1) % 4
    return all_objects, objects


def point_tables(source, temperature):
    pairs = pd.read_pickle(source / f"pairs_list_radar_{temperature}_masked.pkl")
    fields = ["max_precip", "temp_moment", "temp", "RE"]
    # Use each station's datetime index, as in cells 149 and 160.
    points = pd.concat([
        frame[fields].assign(station=i).reset_index()
        for i, frame in enumerate(pairs) if len(frame)
    ])
    points = points.loc[points.temp.notna()].copy()
    # In cell 151 groupby(...).max(['RE']) took the maximum of EACH
    # numeric field independently. Selecting the row with maximum RE
    # would change the temperature and peak precipitation of some events.
    unique = points.groupby("DateTime").max(numeric_only=True)
    return points, unique


def match_events(objects, unique):
    objects["DateTime_hour"] = objects.DateTime.dt.floor("h")
    objects["in_wasko"] = objects.DateTime_hour.isin(unique.index.floor("h"))
    # Keep the first largest object at each timestamp, preserving seasonal
    # order in case of a tie. Align the point data by the exact timestamp.
    candidates = objects.loc[objects.in_wasko].reset_index()
    largest = candidates.groupby("DateTime").area.idxmax()
    common = candidates.loc[largest].set_index("DateTime")
    common["RE"] = unique.RE
    common["t_match_gauge"] = unique.temp
    common["pmax_gauge"] = unique.max_precip
    common["central_station"] = unique.station
    common["sqrt_area"] = np.sqrt(common.area)
    for column in ("area", "RE"):
        common[f"common_{column}_percentile"] = percentile_rank(common[column], common[column])
    return common


def build_tables(source):
    """Build five lists from the two radar-object and two point-pair files."""
    tables = {name: [] for name in TABLES}
    for temperature in TEMPERATURES:
        all_objects, objects = object_tables(source, temperature)
        points, unique = point_tables(source, temperature)
        common = match_events(objects, unique)
        tables["rad_all"].append(all_objects)
        tables["loch_list"].append(objects)
        tables["wasko_list"].append(points)
        tables["wasko_list_unique_date"].append(unique)
        tables["loch_wasko_list"].append(common)
        print(f"{temperature} — {len(all_objects):,} all objects, {len(points):,} point events, "
              f"{len(common):,} common events")

    # Figure 5, cell 166. The historical lists used opposite orders.
    # Common Tdew events were ranked against all Tair objects and vice versa.
    for common, reference in zip(tables["loch_wasko_list"], reversed(tables["rad_all"])):
        for column in ("area", "Ismax"):
            common[f"{column}_percentile"] = percentile_rank(reference[column], common[column])
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PAPER_PKL,
                        help="Directory with matched radar and masked point-pair files.")
    parser.add_argument("--output-dir", type=Path, default=PAPER_EVENTS,
                        help="Directory for the five derived paper tables.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing derived tables.")
    args = parser.parse_args()
    output = args.output_dir
    paths = {name: output / f"{name}.pkl" for name in TABLES}
    for path in paths.values():
        if path.exists() and not args.overwrite:
            parser.error(f"{path} already exists. Use a fresh output directory or --overwrite.")
    tables = build_tables(args.input_dir)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        for name, path in paths.items():
            pd.to_pickle(tables[name], Path(staging) / path.name)
        for path in paths.values():
            (Path(staging) / path.name).replace(path)
            print(f"Wrote {path}")


if __name__ == "__main__":
    main()
