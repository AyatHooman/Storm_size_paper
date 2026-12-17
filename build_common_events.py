"""Build the radar and point event tables for Figures 4 to 7. All lists use the order [Tdew, Tair].

A common event is an hour in which a point-based rain field exists and the radar object over its central
station is fully seen by the radar. Each hour keeps one field, the one with the largest effective radius.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from preprocessing import data_loader
from preprocessing.config import INPUTS, PAPER_EVENTS, PAPER_PKL
from preprocessing.rebuild import nearest_temperature

TEMPERATURES = ("Tdew", "Tair")
TABLES = ("rad_all", "wasko_list", "wasko_list_unique_date", "loch_wasko_list")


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
    all_objects = pd.concat([season.reset_index() for season in seasons], ignore_index=True)
    # A few dew points are far too low to be real.
    if temperature == "Tdew":
        all_objects = all_objects.loc[all_objects.t_match > -20].copy()
    for column in ("area", "Ismax"):
        all_objects[f"{column}_percentile"] = percentile_rank(all_objects[column], all_objects[column])
    # SON=0, DJF=1, MAM=2, JJA=3.
    all_objects["season"] = (all_objects.DateTime.dt.month % 12 // 3 + 1) % 4
    return all_objects


def point_tables(source, temperature):
    pairs = pd.read_pickle(source / f"pairs_list_radar_{temperature}_masked.pkl")
    points = pd.concat([frame.assign(station=i).reset_index() for i, frame in enumerate(pairs) if len(frame)])
    points = points[points.temp.notna()].reset_index(drop=True)
    # Keep one whole field per hour, so that size, temperature, peak rain and station belong together.
    unique = points.loc[points.groupby("DateTime").RE.idxmax()].set_index("DateTime").sort_index()
    return points, unique


def match_events(source, temperature, unique):
    """Pair each rain field with the radar object over its central station in the same hour."""
    # These tables hold every hour of each storm, without the hours at the edge of the radar view.
    hourly = pd.concat(data_loader.load_radar_data_obj_hr_all_06mmhr()).rename_axis("DateTime").reset_index()
    over_gauge = pd.read_feather(INPUTS / "hourly_06_maps" / "gauge_objects.ftr").set_index("datetime")
    events = unique.reset_index()
    hours = over_gauge.reindex(events.DateTime.dt.floor("h"))
    events["label"] = hours.to_numpy()[np.arange(len(events)), events.station.astype(int)]
    found = events.label > 0
    common = events.merge(hourly.astype({"label": "int64"}), on=["DateTime", "label"], how="inner")
    print(f"{temperature}: {len(events):,} fields, {int(found.sum()):,} with an object over the central station, "
          f"{len(common):,} with that object fully seen")
    means = pd.read_pickle(source / f"{temperature}_24h_mean.pkl").reindex(common.DateTime).to_numpy()
    x, y = (np.asarray(pd.read_pickle(source / f"{v}loc_list.pkl"), float) for v in "xy")
    common["d_match"], common["t_match"] = nearest_temperature(common, means, x, y)
    common = common[(common.Iave > 0) & (common.d_match < 60)].set_index("DateTime").sort_index()
    common = common.rename(columns={"temp": "t_match_gauge", "max_precip": "pmax_gauge", "station": "central_station"})
    common["sqrt_area"] = np.sqrt(common.area)
    for column in ("area", "RE"):
        common[f"common_{column}_percentile"] = percentile_rank(common[column], common[column])
    return common


def build_tables(source):
    """Build the four lists from the storm and point-event tables."""
    tables = {name: [] for name in TABLES}
    for temperature in TEMPERATURES:
        all_objects = object_tables(source, temperature)
        points, unique = point_tables(source, temperature)
        common = match_events(source, temperature, unique)
        tables["rad_all"].append(all_objects)
        tables["wasko_list"].append(points)
        tables["wasko_list_unique_date"].append(unique)
        tables["loch_wasko_list"].append(common)
        print(f"{temperature} — {len(all_objects):,} all objects, {len(points):,} point events, "
              f"{len(common):,} common events")

    # Figure 5 ranks the storms of the common events among all storms with the same temperature.
    for common, reference in zip(tables["loch_wasko_list"], tables["rad_all"]):
        for column in ("area", "Ismax"):
            common[f"{column}_percentile"] = percentile_rank(reference[column], common[column])
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=PAPER_PKL,
                        help="Directory with matched radar and masked point-pair files.")
    parser.add_argument("--output-dir", type=Path, default=PAPER_EVENTS,
                        help="Directory for the event tables.")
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
