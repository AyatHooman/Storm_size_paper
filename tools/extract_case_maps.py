"""Cut the two Figure 7 example hours out of the tracked hourly radar maps.

The tracked maps are about 8 GB per season, and Figure 7 shows one hour from
each of two files. This writes those two hours as small files so the figure
does not depend on the full archive. Run it once; the output is already in
Data/Scalling_paper/inputs/SydneyRadar/tracked_hourly_cases.
"""
import argparse
from pathlib import Path

import pandas as pd
import xarray as xr

SOURCE = Path("/g/data/w40/ha4780/z5194283/Sydney_hourly_convolved_maps_tracked")
CASES = {
    "2003-04-24 15:00": "20030301_0000_20030531_2200.nc",
    "2008-11-29 10:00": "20080901_0000_20081130_2200.nc",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stamp, name in CASES.items():
        time = pd.Timestamp(stamp)
        with xr.open_dataset(args.source / name) as maps:
            hour = maps[["fcst_raw", "fcst_object_id", "longitude", "latitude"]].sel(time=[time]).load()
        hour.attrs["source_file"] = str(args.source / name)
        target = args.output_dir / f"tracked_{time:%Y%m%d_%H%M}.nc"
        hour.to_netcdf(target, encoding={v: {"zlib": True} for v in hour.data_vars})
        print(f"Wrote {target}")


if __name__ == "__main__":
    main()
