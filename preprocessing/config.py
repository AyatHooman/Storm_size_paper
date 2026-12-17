"""File locations for the paper."""
import os
from pathlib import Path

import numpy as np

DATA_ROOT = Path(os.getenv('SCALLING_DATA_DIR', '/g/data/er4/ha4780/Data/Scalling_paper')).expanduser().resolve()
INPUTS = DATA_ROOT / 'inputs'
# Pickles regenerated in October 2025 by the reorganised preprocessing.
INTERMEDIATE = DATA_ROOT / 'intermediate_pkl_files'
# Set the environment variable ONE_GAUGE_PER_SITE=1 to count gauges within 3 km of each other as one station.
# The tables and figures of that version go to separate folders.
ONE_GAUGE_PER_SITE = bool(os.getenv('ONE_GAUGE_PER_SITE'))
VERSION = '_one_gauge_per_site' if ONE_GAUGE_PER_SITE else ''
# Corrected tables, written by preprocessing/rebuild.py, and the event tables for Figures 4-7,
# written by build_common_events.py.
PAPER_PKL = DATA_ROOT / f'corrected_pkl_files{VERSION}'
PAPER_EVENTS = DATA_ROOT / f'corrected_events{VERSION}'
# The tables behind the published figures.
PUBLISHED_PKL = DATA_ROOT / 'original_pkl_files'
PUBLISHED_EVENTS = DATA_ROOT / 'paper_events'
CARTOPY_DIR = INPUTS / 'cartopy'
FIGURES = Path(__file__).resolve().parents[1] / f'figures{VERSION}'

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

# Gauges left out of the rain fields. Record 20 is gauge 5 again (068228), from an earlier data delivery.
# The others stand next to another gauge: four at Nowra (by gauge 1) and one at Port Kembla (by gauge 10).
LEFT_OUT = (20, 3, 6, 12, 13, 14) if ONE_GAUGE_PER_SITE else (20,)

DATA_PATHS = {
    'aws_info_file': INPUTS / 'Gauge' / 'stations.csv',
    'clutter_dates': INPUTS / 'SydneyRadar' / 'Clutter_dates',
    'radar_pixels_base': INPUTS / 'Gauge' / 'radar_pixels_over_gauges' / 'radar_station_',
    'topo_file': INPUTS / 'topography' / 'umnsaa_pa000',
    'radar_sample_file': INPUTS / 'SydneyRadar' / '03_19971005_RAINRATE.nc',
    'feather_files_dir': INPUTS / 'Gauge' / 'scalling_ftr',
}

def get_station_config():
    return STATIONS

def get_data_paths():
    return DATA_PATHS
