"""Rebuild the station, point-event and radar-object data used by the paper.

Run from the project root with python -m preprocessing.rebuild.
Each stage reads the previous stage's files from the same output directory.
The paper figures can use the migrated intermediates directly.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from . import data_loader as loader
from .config import INTERMEDIATE


def precipitation(read, save):
    """Station coordinates, 1-hour series, paired dates and masked precipitation."""
    stations, lat, lon = loader.load_aws_station_info()
    map_ids, map_indexes, selected = loader.get_selected_station_variables(stations, lat, lon)
    sample, _, _, x, y = loader.find_radar_pixel_locations(lat, lon, selected)
    sample.close()
    observations = loader.load_all_feather_files()
    for name, value in (
        ("Data", stations), ("Data_all", observations),
        ("st_lat", lat), ("st_lon", lon), ("xloc_list", x), ("yloc_list", y),
        ("selected_stations", selected),
        ("selected_stations_for_map_only", map_ids),
        ("selected_stations_index_for_map_only", map_indexes),
    ):
        save(name, value)

    gauge = loader.create_gauge_data_precip(observations, selected)
    radar = loader.create_radar_data_precip(selected, x, y)
    matched_radar, matched_gauge = loader.create_matched_data_original_logic(radar, gauge)
    save("Guage_data_precip", gauge)
    save("Radar_data_precip", radar)
    save("Guage_data_precip_matched", matched_gauge)
    save("Radar_data_precip_matched", matched_radar)
    for use_th01, suffix in ((False, ""), (True, "_th01")):
        masked = loader.create_radar_data_precip_masked_simple(selected, x, y, use_th01=use_th01)
        save("Radar_data_precip_masked" + suffix, masked)


def pairs(read, save):
    """Construct the original twelve point-event datasets."""
    settings = (read("Data_all"), read("selected_stations"), read("xloc_list"), read("yloc_list"))
    for source, versions in (
        ("Guage_data_precip", ("gauge_Tair",)),
        ("Guage_data_precip_matched", ("gauge_Tair_matched", "gauge_Tdew_matched")),
        ("Radar_data_precip", ("radar_Tdew", "radar_Tair", "radar_RH")),
        ("Radar_data_precip_matched", ("radar_Tdew_matched", "radar_Tair_matched")),
        ("Radar_data_precip_masked", ("radar_Tair_masked", "radar_Tdew_masked")),
        ("Radar_data_precip_masked_th01", ("radar_Tair_masked_th01", "radar_Tdew_masked_th01")),
    ):
        series = read(source)
        for version in versions:
            name = "pairs_list_" + version
            create = getattr(loader, "create_" + name)
            save(name, create(series, *settings))


def temperatures(read, save):
    """Station temperatures at snapshot and hourly radar-object times."""
    data = read("Data_all")
    selected = read("selected_stations")
    snapshots = loader.load_radar_data_obj()
    for variable in ("Tair", "Tdew"):
        name = "Guage_data_macthed_" + variable
        prefix = "create_guage_data_matched_" + variable.lower()
        base = getattr(loader, prefix + "_nodelay")(data, selected, snapshots)
        save(name + "_nodelay", base)
        save(name + "_3hr", getattr(loader, prefix + "_3hr")(base, selected))
    del base, snapshots

    for threshold in ("06mmhr", "01mmhr"):
        radar = getattr(loader, "load_radar_data_obj_hr_all_" + threshold)()
        for variable in ("Tdew", "Tair"):
            name = "Guage_data_macthed_" + variable
            prefix = "create_guage_data_matched_" + variable.lower()
            suffix = "_all_hr_" + threshold
            base = getattr(loader, prefix + "_nodelay" + suffix)(data, selected, radar)
            save(name + "_nodelay" + suffix, base)
            shifts = getattr(loader, prefix + "_nhr" + suffix)(base, selected)
            save(name + "_nhr" + suffix, shifts)
            average = getattr(loader, prefix + "24hrave_nhr" + suffix)(shifts)
            save(name + "24hrave_nhr" + suffix, average)
            del base, shifts, average


def objects(read, save):
    """Match hourly storm objects to 24-hour temperature averages."""
    settings = (read("selected_stations"), read("xloc_list"), read("yloc_list"))
    for threshold in ("06mmhr", "01mmhr"):
        radar = getattr(loader, "load_radar_data_obj_hr_all_" + threshold)()
        for variable in ("Tair", "Tdew"):
            averages = read(f"Guage_data_macthed_{variable}24hrave_nhr_all_hr_{threshold}")
            no_delay = [[row["Temp 0hr"] if len(row) else [] for row in season]
                        for season in averages]
            match = getattr(loader, f"create_radar_3d_matched_{threshold}_{variable.lower()}")
            seasons = match(radar, no_delay, *settings)
            filtered = [frame.loc[(frame.Iave > 0) & (frame.d_match < 60)] for frame in seasons]
            save(f"Radar_data_obj_3d_matched_hr_all_{threshold}_{variable}", filtered)
            del averages, no_delay, seasons, filtered


STAGES = {
    "precipitation": precipitation,
    "pairs": pairs,
    "temperatures": temperatures,
    "objects": objects,
}


def rebuild(stage="all", output_dir=INTERMEDIATE, overwrite=False):
    """Save completed stages without modifying existing files unless requested."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    def read(name):
        return pd.read_pickle(output_dir / f"{name}.pkl")

    for name in STAGES if stage == "all" else (stage,):
        print(f"Running {name} in {output_dir}")
        with TemporaryDirectory(dir=output_dir) as temporary:
            def save(key, value):
                filename = f"{key}.pkl"
                target = output_dir / filename
                if target.exists() and not overwrite:
                    raise FileExistsError(f"{target} already exists. Choose a fresh directory or use --overwrite.")
                pd.to_pickle(value, Path(temporary) / filename)

            STAGES[name](read, save)
            for path in sorted(Path(temporary).glob("*.pkl")):
                target = output_dir / path.name
                path.replace(target)
                print(f"Saved {target.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    parser.add_argument("--output-dir", type=Path, default=INTERMEDIATE,
                        help="Directory for all stages. Use a fresh path for a separate rebuild.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing intermediates.")
    args = parser.parse_args()
    rebuild(args.stage, args.output_dir, args.overwrite)
