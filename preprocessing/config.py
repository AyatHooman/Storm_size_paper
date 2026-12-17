"""File locations and the historical input order for the paper."""
import os
from pathlib import Path

import numpy as np

DATA_ROOT = Path(os.getenv('SCALLING_DATA_DIR', '/g/data/er4/ha4780/Data/Scalling_paper')).expanduser().resolve()
INPUTS = DATA_ROOT / 'inputs'
# Pickles saved from the 2024 notebook. These reproduce the published figures.
PAPER_PKL = DATA_ROOT / 'original_pkl_files'
# Pickles regenerated in October 2025 by the reorganised preprocessing.
INTERMEDIATE = DATA_ROOT / 'intermediate_pkl_files'
# Event tables for Figures 4-7, written by build_common_events.py.
PAPER_EVENTS = DATA_ROOT / 'paper_events'
CARTOPY_DIR = INPUTS / 'cartopy'
FIGURES = Path(__file__).resolve().parents[1] / 'figures'

# The paper never matched station 0's temperature to a storm object, which
# leaves about 3% of objects without t_match. True matches all 29 stations,
# as the October 2025 code did, and changes Figures 4-6.
MATCH_STATION_0 = False

# The original code listed these files without sorting, so the order depended
# on the filesystem. Both tuples keep the order of the saved tables, which is
# what the paper used. Position i holds file GAUGE_FILE_ORDER[i], so the gauge
# record at a position is not the station whose coordinates sit there, and
# seasons 0 and 3 read each other's boundary-storm file. Sorted order,
# tuple(range(29)) and (0, 1, 2, 3), pairs them correctly but changes the results.
GAUGE_FILE_ORDER = (2, 0, 12, 5, 15, 8, 24, 7, 20, 17, 1, 23, 3, 18, 28, 14, 16, 9, 4, 6, 26, 13, 25, 19, 27, 11, 21, 10, 22)
CONNECTED_FILE_ORDER = (3, 1, 2, 0)

# Station information and selection
STATIONS = {
    # All original stations (29 total)
    'all_stations': list(range(29)),  # All 29 station indices (0-based)
    'all_station_ids': ['070330','068072','068151','068180','068192','068228','068236','068239','068241','068242','068253','068257','068258','068259','068260','068262','068263','068264','069128','069132','068228','067119','067113','067108','067105','066194','066137','066062','066037'],
    'station_suffixes': ["_999999999911856.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_999999999911844.txt","_46163679534753.txt","_46163679534753.txt","_46163679534753.txt","_46163679534753.txt","_46163679534753.txt","_46163679534753.txt","_46163679534753.txt","_46163679534753.txt","_46163679534753.txt"],
    
    # Selected stations subset (22 stations) - matches Scalling_new analysis
    'selected_stations_for_map_only': [2,4,5,6,7,8,9,10,11,12,14,15,17,18,19,21,23,24,25,26,27,29],  # 1-based indices from original notebook
}

# Calculate selected station indices (0-based) from selected_stations_for_map_only (1-based)
STATIONS['selected_stations_index_for_map_only'] = (np.asarray(STATIONS['selected_stations_for_map_only'])-1).astype(int)  # Exact calculation from original notebook

# The analysis loads all 29 station records. Only the map uses the subset.
STATIONS['selected_stations'] = STATIONS['all_stations']

DATA_PATHS = {
    'aws_info_file': INPUTS / 'Gauge' / 'stations.csv',
    'clutter_dates': INPUTS / 'SydneyRadar' / 'Clutter_dates',
    'radar_pixels_base': INPUTS / 'Gauge' / 'radar_pixels_ftr' / 'radar_station_',
    'topo_file': INPUTS / 'topography' / 'umnsaa_pa000',
    'radar_sample_file': INPUTS / 'SydneyRadar' / '03_19971005_RAINRATE.nc',
    'feather_files_dir': INPUTS / 'Gauge' / 'scalling_ftr',
}

def get_station_config():
    return STATIONS

def get_data_paths():
    return DATA_PATHS
