"""
Data loading utilities for the Scaling Analysis project.

This module contains functions to load various data sources including:
- AWS station information
- Precipitation data from feather files
- Radar data
- Topographic data
"""

import pandas as pd
import numpy as np
import xarray as xr
import os
from datetime import datetime
from netCDF4 import Dataset

if __package__:
    from .config import INPUTS, GAUGE_FILE_ORDER, CONNECTED_FILE_ORDER, MATCH_STATION_0, get_data_paths, get_station_config
else:
    from config import INPUTS, GAUGE_FILE_ORDER, CONNECTED_FILE_ORDER, MATCH_STATION_0, get_data_paths, get_station_config

STATION_0_OFFSET = 0 if MATCH_STATION_0 else 1


def load_aws_station_info():
    """Read coordinates in the order used for the station-to-pixel mapping."""
    Data = pd.read_csv(get_data_paths()['aws_info_file'])
    Data = Data[Data.Site.notna()]
    st_lat, st_lon = [], []
    for station in get_station_config()['all_station_ids']:
        info = Data[Data.Site == int(station)]
        if len(info) != 1:
            raise ValueError(f'Expected one coordinate pair for station {station}')
        st_lat.extend(info.Lat.astype(float))
        st_lon.extend(info.Lon.astype(float))
    return Data, st_lat, st_lon


def load_all_feather_files():
    """Reproduce the input order of the notebook run used for the saved pairs."""
    directory = get_data_paths()['feather_files_dir']
    data = []
    for i in GAUGE_FILE_ORDER:
        frame = pd.read_feather(directory / f'Data_{i:02d}.ftr')
        frame.set_index(frame.DateTime, inplace=True)
        data.append(frame)
    return data


def load_topographic_data():
    """Load the surface altitude field used for the station map."""
    import iris
    return xr.DataArray.from_iris(iris.load(str(get_data_paths()['topo_file']), 'surface_altitude')[0])


def find_radar_pixel_locations(st_lat, st_lon, selected_stations):
    """Find the closest radar pixels using the original maximum coordinate difference."""
    samplefile = get_data_paths()['radar_sample_file']
    with xr.open_dataset(samplefile) as ds:
        xloc_list, yloc_list = [], []
        for s in range(len(selected_stations)):
            c = np.maximum(np.abs(ds.longitude-st_lon[s]), np.abs(ds.latitude-st_lat[s]))
            ([xloc], [yloc]) = np.where(c == np.min(c))
            xloc_list.append(xloc)
            yloc_list.append(yloc)
    file = Dataset(samplefile, 'r')
    return file, file.variables['longitude'][:,:], file.variables['latitude'][:,:], xloc_list, yloc_list


def get_selected_station_variables(Data, st_lat, st_lon):
    """
    Create selected station variables exactly as in original notebook.

    This replicates the original code:
    selected_stations_for_map_only=[2,4,5,6,7,8,9,10,11,12,14,15,17,18,19,21,23,24,25,26,27,29]
    selected_stations_index_for_map_only=(np.asarray(selected_stations_for_map_only)-1).astype(int)

    Parameters:
    -----------
    Data : pandas.DataFrame
        Full AWS station data
    st_lat : list
        All station latitudes
    st_lon : list
        All station longitudes

    Returns:
    --------
    tuple
        (selected_stations_for_map_only, selected_stations_index_for_map_only, selected_stations)
    """
    station_config = get_station_config()

    selected_stations_for_map_only = station_config['selected_stations_for_map_only']
    selected_stations_index_for_map_only = station_config['selected_stations_index_for_map_only']  # Get pre-calculated indices from config
    selected_stations = station_config['all_stations']

    print(f"Selected stations subset:")
    print(f"├── selected_stations_for_map_only (1-based): {selected_stations_for_map_only}")
    print(f"├── selected_stations_index_for_map_only (0-based): {list(selected_stations_index_for_map_only)}")
    print(f"└── selected_stations array: {len(selected_stations)} stations")

    return selected_stations_for_map_only, selected_stations_index_for_map_only, selected_stations

def create_gauge_data_precip(Data_all, selected_stations):
    """
    Create Gauge precipitation data exactly as in original notebook lines 249-268.

    This replicates the original code:
    varibale='Precipitation'
    Guage_data_precip=list()
    for st in selected_stations:
        Data=Data_all[st].copy()
        ...processing...
        Guage_data_precip.append(Data_resampled.copy())

    Parameters:
    -----------
    Data_all : list
        List of all station DataFrames
    selected_stations : array-like
        Selected station indices

    Returns:
    --------
    list
        List of processed precipitation DataFrames (Guage_data_precip)
    """
    import datetime

    varibale = 'Precipitation'
    Guage_data_precip = list()

    print(f"🔄 Creating Gauge precipitation data for {len(selected_stations)} stations...")

    for st in selected_stations:
        print(f"Processing station {st}")
        Data = Data_all[st].copy()
        Data['Precipitation'].replace('      ', np.nan, inplace=True)
        Data['Precipitation'] = Data['Precipitation']  # .astype('float')*60
        Data = Data[Data[varibale].notna()]
        Data = Data[Data.Quality.isin(['Y', 'N', 'F', ' '])]
        Data = Data[Data.Precipitation < 250]

        dt = 60
        Data_resampled = Data[varibale].resample(str(dt) + 'min').mean()
        Data_resampled_before_count = Data[varibale].resample(str(dt) + 'min').count() / dt
        Data_resampled = Data_resampled[Data_resampled_before_count >= 0.8]

        Data_resampled = Data_resampled[Data_resampled.notna()]

        Guage_data_precip.append(Data_resampled.copy())

    print(f"✅ Created Gauge precipitation data: {len(Guage_data_precip)} stations processed")
    return Guage_data_precip

def load_clutter_dates():
    """
    Load radar clutter dates exactly as in original notebook.

    Returns:
    --------
    numpy.array
        Array of clutter dates
    """
    import datetime

    data_paths = get_data_paths()
    clutterfile = data_paths['clutter_dates']

    if not os.path.exists(clutterfile):
        print(f"Warning: Clutter dates file not found at {clutterfile}")
        return np.array([])

    try:
        f = open(clutterfile, "r")
        lines = f.readlines()
        f.close()
        clutter_dates_maual = list()
        for d in range(len(lines)):
            clutter_dates_maual.append(datetime.date(
                int(lines[d][:4]), int(lines[d][4:6]), int(lines[d][6:8])))
        clutter_dates = np.asarray(clutter_dates_maual)

        print(f"Loaded {len(clutter_dates)} clutter dates")
        return clutter_dates

    except Exception as e:
        print(f"Error loading clutter dates: {e}")
        return np.array([])

def create_radar_data_precip(selected_stations, xloc_list, yloc_list):
    """
    Create Radar precipitation data exactly as in original notebook lines 386-434.

    This replicates the original code for creating Radar_data_precip from radar station files.

    Parameters:
    -----------
    selected_stations : array-like
        Selected station indices
    xloc_list : list
        List of x-coordinates for radar pixels
    yloc_list : list
        List of y-coordinates for radar pixels

    Returns:
    --------
    list
        List of processed radar precipitation DataFrames (Radar_data_precip)
    """
    import datetime

    data_paths = get_data_paths()

    # Load clutter dates internally
    clutter_dates = load_clutter_dates()

    print(f"🔄 Loading radar station data for {len(selected_stations)} stations...")

    # First load radar station data
    radar_station_list = list()
    for st in range(len(selected_stations)):
        radar_file = f"{data_paths['radar_pixels_base']}{st:02d}.ftr"

        if not os.path.exists(radar_file):
            print(f"Warning: Radar file not found: {radar_file}")
            radar_station_list.append(pd.DataFrame())
            continue

        try:
            df = pd.read_feather(radar_file)
            df.set_index('index', inplace=True)
            df.columns = df.columns.astype(int)

            df['DateTime1'] = df.index.to_numpy().astype('datetime64[D]')
            # Filter out the rows in df where the DateTime value is in clutter_dates
            df = df[~df['DateTime1'].isin(pd.to_datetime(clutter_dates).to_numpy().astype('datetime64[D]'))]

            radar_station_list.append(df)
            print(f"Loaded radar data for station {st}: {df.shape}")

        except Exception as e:
            print(f"Error loading radar file {radar_file}: {e}")
            radar_station_list.append(pd.DataFrame())

    print(f"✅ Loaded radar station data: {len(radar_station_list)} files")

    # Now process radar precipitation data
    th = 0.1
    varibale = 'Precipitation'
    Radar_data_precip = list()

    print(f"🔄 Creating Radar precipitation data...")

    for st in selected_stations:
        print(f"Processing radar station {st}")
        Data = radar_station_list[st].copy()

        if Data.empty:
            Radar_data_precip.append(list())
            continue

        Data = Data.rename(columns={0: 'Precipitation'})
        Data = Data[Data[varibale].notna()]
        Data = Data[Data[varibale] >= th]

        if len(Data) > 0:
            change_res_index = np.where(Data.index >= datetime.datetime(2012, 12, 10))[0][0]

            Data_resampled_before_count = Data.Precipitation.iloc[:change_res_index].resample('60min').count() / 6
            Data_resampled_after_count = Data.Precipitation.iloc[change_res_index:].resample('60min').count() / 10

            Data_resampled_count = pd.concat([Data_resampled_before_count, Data_resampled_after_count])

            Data_resampled_before = Data.Precipitation.iloc[:change_res_index].resample('60min').mean()
            Data_resampled_after = Data.Precipitation.iloc[change_res_index:].resample('60min').mean()
            Data_resampled = pd.concat([Data_resampled_before, Data_resampled_after])

            Data_resampled = Data_resampled[Data_resampled_count >= 0.8]
            Data_resampled = Data_resampled[Data_resampled.notna()]

            Radar_data_precip.append(Data_resampled.copy())
        else:
            Radar_data_precip.append(list())

    print(f"✅ Created Radar precipitation data: {len(Radar_data_precip)} stations processed")
    return Radar_data_precip

def create_matched_data_original_logic(Radar_data_precip, Guage_data_precip):
    """
    Create matched radar and gauge data using EXACT original notebook logic.

    This function replicates exactly:
    import numpy as np
    Radar_data_precip_matched=[]
    Guage_data_precip_matched=[]
    for st in range (len(Guage_data_precip)):
        if len(Radar_data_precip[st])>0 and len(Guage_data_precip[st])>0:
            tmax=min(Radar_data_precip[st].index.max(),Guage_data_precip[st].index.max())
            tmin=max(Radar_data_precip[st].index.min(),Guage_data_precip[st].index.min())
            Radar_data_precip_matched.append(Radar_data_precip[st][(Radar_data_precip[st].index>=tmin) & (Radar_data_precip[st].index<=tmax)])
            Guage_data_precip_matched.append(Guage_data_precip[st][(Guage_data_precip[st].index>=tmin) & (Guage_data_precip[st].index<=tmax)])
        else:
            Radar_data_precip_matched.append([])
            Guage_data_precip_matched.append([])

    Parameters:
    -----------
    Radar_data_precip : list
        List of radar precipitation DataFrames
    Guage_data_precip : list
        List of gauge precipitation DataFrames

    Returns:
    --------
    tuple
        (Radar_data_precip_matched, Guage_data_precip_matched) - exact original logic
    """
    import numpy as np

    print(f"🔄 Creating matched data using EXACT original logic...")

    Radar_data_precip_matched = []
    Guage_data_precip_matched = []

    for st in range(len(Guage_data_precip)):
        if len(Radar_data_precip[st]) > 0 and len(Guage_data_precip[st]) > 0:
            tmax = min(Radar_data_precip[st].index.max(), Guage_data_precip[st].index.max())
            tmin = max(Radar_data_precip[st].index.min(), Guage_data_precip[st].index.min())
            Radar_data_precip_matched.append(Radar_data_precip[st][(Radar_data_precip[st].index >= tmin) & (Radar_data_precip[st].index <= tmax)])
            Guage_data_precip_matched.append(Guage_data_precip[st][(Guage_data_precip[st].index >= tmin) & (Guage_data_precip[st].index <= tmax)])
        else:
            Radar_data_precip_matched.append([])
            Guage_data_precip_matched.append([])

    print(f"✅ Created matched data: {len(Radar_data_precip_matched)} radar, {len(Guage_data_precip_matched)} gauge")
    return Radar_data_precip_matched, Guage_data_precip_matched

def create_gauge_data_precip_matched(Radar_data_precip, Guage_data_precip):
    """
    Create gauge precipitation data matched using original logic - wrapper function.

    Parameters:
    -----------
    Radar_data_precip : list
        List of radar precipitation DataFrames
    Guage_data_precip : list
        List of gauge precipitation DataFrames

    Returns:
    --------
    list
        List of matched gauge precipitation DataFrames (Guage_data_precip_matched)
    """
    _, Guage_data_precip_matched = create_matched_data_original_logic(Radar_data_precip, Guage_data_precip)
    return Guage_data_precip_matched

def create_radar_data_precip_matched(Radar_data_precip, Guage_data_precip):
    """
    Create radar precipitation data matched using original logic - wrapper function.

    Parameters:
    -----------
    Radar_data_precip : list
        List of radar precipitation DataFrames
    Guage_data_precip : list
        List of gauge precipitation DataFrames

    Returns:
    --------
    list
        List of matched radar precipitation DataFrames (Radar_data_precip_matched)
    """
    Radar_data_precip_matched, _ = create_matched_data_original_logic(Radar_data_precip, Guage_data_precip)
    return Radar_data_precip_matched

def create_radar_data_precip_masked(selected_stations, clutter_dates, file_suffix="_not_touched",
                                   base_path="radar_pixels_masked_ftr", th=0):
    """
    Create masked radar precipitation data exactly as in original notebook.

    Parameters:
    -----------
    selected_stations : array-like
        Selected station indices
    clutter_dates : array-like
        Array of clutter dates to exclude
    file_suffix : str
        Suffix for the radar station files
    base_path : str
        Base path for the radar files (masked_ftr or masked_ftr_th01)
    th : float
        Precipitation threshold

    Returns:
    --------
    list
        List of processed masked radar precipitation DataFrames
    """
    data_paths = get_data_paths()

    print(f"🔄 Loading masked radar station data for {len(selected_stations)} stations...")

    # Load masked radar station data
    radar_station_list_masked = list()
    for st in range(len(selected_stations)):
        radar_file = INPUTS / 'Gauge' / base_path / f"radar_station_{st:02d}{file_suffix}.ftr"

        if not os.path.exists(radar_file):
            print(f"Warning: Masked radar file not found: {radar_file}")
            radar_station_list_masked.append(pd.DataFrame())
            continue

        try:
            df = pd.read_feather(radar_file)
            df = df.rename(columns={'time': 'index'})
            df.set_index('index', inplace=True)
            df.columns = df.columns.astype(int)

            df['DateTime1'] = df.index.to_numpy().astype('datetime64[D]')
            # Filter out the rows in df where the DateTime value is in clutter_dates
            df = df[~df['DateTime1'].isin(pd.to_datetime(clutter_dates).to_numpy().astype('datetime64[D]'))]

            df = df[~df.index.duplicated(keep='first')]
            radar_station_list_masked.append(df)
            print(f"Loaded masked radar data for station {st}: {df.shape}")

        except Exception as e:
            print(f"Error loading masked radar file {radar_file}: {e}")
            radar_station_list_masked.append(pd.DataFrame())

    print(f"✅ Loaded masked radar station data: {len(radar_station_list_masked)} files")

    # Process masked radar precipitation data
    varibale = 'Precipitation'
    Radar_data_precip_masked = list()

    print(f"🔄 Creating masked radar precipitation data...")

    for st in selected_stations:
        print(f"Processing masked radar station {st}")
        Data = radar_station_list_masked[st].copy()

        if Data.empty:
            Radar_data_precip_masked.append(list())
            continue

        Data = Data.rename(columns={0: 'Precipitation'})
        Data = Data[Data[varibale].notna()]
        Data = Data[Data[varibale] > th]
        Data = Data.Precipitation

        if len(Data) > 0:
            Radar_data_precip_masked.append(Data.copy())
        else:
            Radar_data_precip_masked.append(list())

    print(f"✅ Created masked radar precipitation data: {len(Radar_data_precip_masked)} stations processed")
    return Radar_data_precip_masked

def create_radar_data_precip_masked_simple(selected_stations, xloc_list, yloc_list, use_th01=False, th=0):
    """
    Simple wrapper to create masked radar data by calling the existing function.

    Parameters:
    -----------
    selected_stations : array-like
        Selected station indices
    xloc_list : list
        List of x-coordinates for radar pixels (not used but kept for compatibility)
    yloc_list : list
        List of y-coordinates for radar pixels (not used but kept for compatibility)
    use_th01 : bool
        If True, use th01 parameters, otherwise use default masked parameters

    Returns:
    --------
    list
        List of masked radar precipitation DataFrames
    """
    # Load clutter dates internally
    clutter_dates = load_clutter_dates()

    if use_th01:
        return create_radar_data_precip_masked(
            selected_stations, clutter_dates,
            file_suffix="_not_touched",
            base_path="radar_pixels_masked_ftr_th01",
            th=th
        )
    else:
        return create_radar_data_precip_masked(selected_stations, clutter_dates)

def create_matched_data(Radar_data_precip, Guage_data_precip):
    """
    Create matched radar and gauge data by synchronizing date ranges.

    Parameters:
    -----------
    Radar_data_precip : list
        List of radar precipitation DataFrames
    Guage_data_precip : list
        List of gauge precipitation DataFrames

    Returns:
    --------
    tuple
        (Radar_data_precip_matched, Guage_data_precip_matched)
    """
    import numpy as np

    print(f"🔄 Creating matched radar and gauge data...")

    Radar_data_precip_matched = []
    Guage_data_precip_matched = []

    for st in range(len(Guage_data_precip)):
        if len(Radar_data_precip[st]) > 0 and len(Guage_data_precip[st]) > 0:
            tmax = min(Radar_data_precip[st].index.max(), Guage_data_precip[st].index.max())
            tmin = max(Radar_data_precip[st].index.min(), Guage_data_precip[st].index.min())

            radar_matched = Radar_data_precip[st][(Radar_data_precip[st].index >= tmin) & (Radar_data_precip[st].index <= tmax)]
            gauge_matched = Guage_data_precip[st][(Guage_data_precip[st].index >= tmin) & (Guage_data_precip[st].index <= tmax)]

            Radar_data_precip_matched.append(radar_matched)
            Guage_data_precip_matched.append(gauge_matched)
        else:
            Radar_data_precip_matched.append([])
            Guage_data_precip_matched.append([])

    print(f"✅ Created matched data: {len(Radar_data_precip_matched)} radar, {len(Guage_data_precip_matched)} gauge")
    return Radar_data_precip_matched, Guage_data_precip_matched

# ==============================================================================
# EXACT COPY FUNCTIONS FOR PAIRS LIST VARIABLES
# These functions are exact copies from the original notebook, one for each
# pairs_list variable to maintain identical logic and parameters
# ==============================================================================

def create_pairs_list_gauge_Tair(Guage_data_precip, Data_all, selected_stations, xloc_list, yloc_list):
    """EXACT copy from original notebook - line by line identical"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    def find_missing_dates(array):
        datez=pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array=pd.DataFrame({"DateTime":datez})
        full_array=full_array.set_index('DateTime')
        full_array['r']=array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def remove_gapped_events(array,date_array,missed_dates):
        event_dates_new=list()
        events_new=list()
        for e in range(len(date_array)):
            dt=np.timedelta64(1,'h')
            if ((date_array[e][-1]+dt in missed_dates) and (array[e][-1]>0)) or ((date_array[e][0]-dt in missed_dates) and (array[e][0]>0)):
                s=1
            else:
                event_dates_new.append(date_array[e])
                events_new.append(array[e])
        return events_new, event_dates_new

    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    # Hardcoded values exactly as in original
    no_field_stations = 5
    field_radius = 60

    temperature='Tair'
    pairs_list_gauge_Tair=list()
    station_list_no=list()
    for st in range(len(selected_stations)):
        print(st)
        Data_resampled=Guage_data_precip[st].copy()
        if len(Data_resampled)>0:
            missed_dates=find_missing_dates(Data_resampled)
            Data_resampled=create_full_dates(Data_resampled)
            Data_resampled[Data_resampled<0]=0

            Data_resampled_mask=Data_resampled+Data_resampled.shift(periods=1)+Data_resampled.shift(periods=2)+Data_resampled.shift(periods=3)+Data_resampled.shift(periods=4)+Data_resampled.shift(periods=5)
            Data_resampled_mask=Data_resampled_mask[Data_resampled_mask.notna()]
            Data_resampled_mask[Data_resampled_mask>0]=1

            Data_resampled_5hr_filled_gap_by_one=Data_resampled+Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one=Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]


            events,event_dates=splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']),np.asarray(Data_resampled_5hr_filled_gap_by_one.index))
            # events,event_dates=remove_gapped_events(events,event_dates,missed_dates)
            date_temp=list()
            precip_temp=list()
            for e in range(len(events)):
                max_index=np.where(np.asarray(events[e])==np.max(events[e]))[0][0]

                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            temp_data=Data_all[st][temperature].copy()
            pairs=pd.DataFrame({'max_precip':precip_temp})
            pairs['DateTime']=date_temp
            pairs=pairs.set_index(pairs['DateTime'])

            t_span=12
            pairs['temp_moment']=temp_data
            df=temp_data
            pairs['temp_moment_sum']=df.rolling(str(t_span)+'h', min_periods=1).sum()+df.iloc[::-1].rolling(str(t_span)+'h',min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count']=df.rolling(str(t_span)+'h', min_periods=1).count()+df.iloc[::-1].rolling(str(t_span)+'h',min_periods=1).count().iloc[::-1]
            pairs['temp']=pairs['temp_moment_sum']/pairs['temp_moment_count']

            sstt=0
            st_array=list()
            std_array=list()
            # st_array.append('max_precip')
            for sta in range(len(selected_stations)):

                if sta!=st:
                    sstt=sstt+1
                    if calc_distance(yloc_list[sta],xloc_list[sta],yloc_list[st],xloc_list[st])<=field_radius and len(Guage_data_precip[sta])>0:
                        pairs['st'+str(sstt)]=Guage_data_precip[sta]
                        pairs['std'+str(sstt)]=Guage_data_precip[sta]*calc_distance(yloc_list[sta],xloc_list[sta],yloc_list[st],xloc_list[st])

                    else:
                        pairs['st'+str(sstt)]=0
                        pairs['std'+str(sstt)]=0

                    st_array.append('st'+str(sstt))


                    std_array.append('std'+str(sstt))


            if len(pairs)>0:
                station_list_no.append(st)
                pairs['COUNT'] = pairs[['max_precip']+st_array].select_dtypes(include='float64').gt(0).sum(axis=1)
                pairs['max_stz']=pairs[['max_precip']+st_array].max(axis=1)
                pairs['iscentre']=np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz']==pairs['max_precip']]=1
                pairs=pairs[pairs.iscentre==1]
                pairs=pairs[pairs.COUNT>=no_field_stations]
                pairs['RE']=pairs[std_array].sum(axis=1)/pairs[['max_precip']+st_array].sum(axis=1)

                pairs_list_gauge_Tair.append(pairs.copy())
            else:
                pairs_list_gauge_Tair.append(list())
        else:
            pairs_list_gauge_Tair.append(list())

    return pairs_list_gauge_Tair

def create_pairs_list_gauge_Tair_matched(Guage_data_precip_matched, Data_all, selected_stations, xloc_list, yloc_list):
    """Exact copy from original notebook for pairs_list_gauge_Tair_matched - updated to use external inputs"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    # Use externally provided data instead of loading internally
    # Guage_data_precip_matched, Data_all, selected_stations, xloc_list, yloc_list are now parameters

    # Exact copy of original notebook code
    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def find_missing_dates(array):
        datez = pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array = pd.DataFrame({"DateTime": datez})
        full_array = full_array.set_index('DateTime')
        full_array['r'] = array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    temperature = 'Tair'
    no_field_stations = 5
    field_radius = 60

    pairs_list_gauge_Tair_matched = list()
    station_list_no = list()
    events_list = list()
    event_dates_list = list()
    RE_list = list()

    for st in range(len(selected_stations)):
        print(st)

        Data_resampled = Guage_data_precip_matched[st].copy()
        if len(Data_resampled) > 0:
            missed_dates = find_missing_dates(Data_resampled)
            Data_resampled = create_full_dates(Data_resampled)
            Data_resampled[Data_resampled < 0] = 0
            Data_resampled_mask = Data_resampled + Data_resampled.shift(periods=1) + Data_resampled.shift(periods=2) + Data_resampled.shift(periods=3) + Data_resampled.shift(periods=4) + Data_resampled.shift(periods=5)
            Data_resampled_mask = Data_resampled_mask[Data_resampled_mask.notna()]
            Data_resampled_mask[Data_resampled_mask > 0] = 1

            Data_resampled_5hr_filled_gap_by_one = Data_resampled + Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one = Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]

            events, event_dates = splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']), np.asarray(Data_resampled_5hr_filled_gap_by_one.index))

            events_list.append(events)
            event_dates_list.append(event_dates)
            date_temp = list()
            precip_temp = list()
            for e in range(len(events)):
                max_index = np.where(np.asarray(events[e]) == np.max(events[e]))[0][0]
                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            pairs = pd.DataFrame({'max_precip': precip_temp})
            pairs['DateTime'] = date_temp
            pairs = pairs.set_index(pairs['DateTime'])

            t_span = 12
            temp_data = Data_all[st][temperature].copy()
            pairs['temp_moment'] = temp_data
            df = temp_data
            pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
            pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']

            sstt = 0
            st_array = list()
            std_array = list()
            for sta in range(len(selected_stations)):
                if sta != st:
                    sstt = sstt + 1
                    if calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st]) <= field_radius and len(Guage_data_precip_matched[sta]) > 0:
                        pairs['st' + str(sstt)] = Guage_data_precip_matched[sta]
                        pairs['std' + str(sstt)] = Guage_data_precip_matched[sta] * calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st])
                    else:
                        pairs['st' + str(sstt)] = 0
                        pairs['std' + str(sstt)] = 0
                    st_array.append('st' + str(sstt))
                    std_array.append('std' + str(sstt))

            if len(pairs) > 0:
                station_list_no.append(st)
                original_pairs = pairs.copy()
                pairs['COUNT'] = pairs[['max_precip'] + st_array].select_dtypes(include='float64').gt(0).sum(axis=1)
                pairs['max_stz'] = pairs[['max_precip'] + st_array].max(axis=1)
                pairs['iscentre'] = np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz'] == pairs['max_precip']] = 1
                pairs = pairs[pairs.iscentre == 1]
                pairs = pairs[pairs.COUNT >= no_field_stations]

                pairs['RE'] = pairs[std_array].sum(axis=1) / pairs[['max_precip'] + st_array].sum(axis=1)
                original_pairs['RE'] = pairs['RE']
                RE_list.append(original_pairs['RE'])
                pairs_list_gauge_Tair_matched.append(pairs.copy())
            else:
                pairs_list_gauge_Tair_matched.append(list())
                RE_list.append(list())

        else:
            pairs_list_gauge_Tair_matched.append(list())
            events_list.append(list())
            event_dates_list.append(list())
            RE_list.append(list())

    return pairs_list_gauge_Tair_matched

def create_pairs_list_gauge_Tdew_matched(Guage_data_precip_matched, Data_all, selected_stations, xloc_list, yloc_list):
    """Exact copy from original notebook for pairs_list_gauge_Tdew_matched - updated to use external inputs"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    # Use externally provided data instead of loading internally
    # Guage_data_precip_matched, Data_all, selected_stations, xloc_list, yloc_list are now parameters

    # Exact copy of original notebook code
    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def find_missing_dates(array):
        datez = pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array = pd.DataFrame({"DateTime": datez})
        full_array = full_array.set_index('DateTime')
        full_array['r'] = array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    temperature = 'Tdew'
    no_field_stations = 5
    field_radius = 60

    pairs_list_gauge_Tdew_matched = list()
    station_list_no = list()
    events_list = list()
    event_dates_list = list()
    RE_list = list()

    for st in range(len(selected_stations)):
        print(st)

        Data_resampled = Guage_data_precip_matched[st].copy()
        if len(Data_resampled) > 0:
            missed_dates = find_missing_dates(Data_resampled)
            Data_resampled = create_full_dates(Data_resampled)
            Data_resampled[Data_resampled < 0] = 0
            Data_resampled_mask = Data_resampled + Data_resampled.shift(periods=1) + Data_resampled.shift(periods=2) + Data_resampled.shift(periods=3) + Data_resampled.shift(periods=4) + Data_resampled.shift(periods=5)
            Data_resampled_mask = Data_resampled_mask[Data_resampled_mask.notna()]
            Data_resampled_mask[Data_resampled_mask > 0] = 1

            Data_resampled_5hr_filled_gap_by_one = Data_resampled + Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one = Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]

            events, event_dates = splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']), np.asarray(Data_resampled_5hr_filled_gap_by_one.index))

            events_list.append(events)
            event_dates_list.append(event_dates)
            date_temp = list()
            precip_temp = list()
            for e in range(len(events)):
                max_index = np.where(np.asarray(events[e]) == np.max(events[e]))[0][0]
                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            pairs = pd.DataFrame({'max_precip': precip_temp})
            pairs['DateTime'] = date_temp
            pairs = pairs.set_index(pairs['DateTime'])

            t_span = 12
            temp_data = Data_all[st][temperature].copy()
            pairs['temp_moment'] = temp_data
            df = temp_data
            pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
            pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']

            sstt = 0
            st_array = list()
            std_array = list()
            for sta in range(len(selected_stations)):
                if sta != st:
                    sstt = sstt + 1
                    if calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st]) <= field_radius and len(Guage_data_precip_matched[sta]) > 0:
                        pairs['st' + str(sstt)] = Guage_data_precip_matched[sta]
                        pairs['std' + str(sstt)] = Guage_data_precip_matched[sta] * calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st])
                    else:
                        pairs['st' + str(sstt)] = 0
                        pairs['std' + str(sstt)] = 0
                    st_array.append('st' + str(sstt))
                    std_array.append('std' + str(sstt))

            if len(pairs) > 0:
                station_list_no.append(st)
                original_pairs = pairs.copy()
                pairs['COUNT'] = pairs[['max_precip'] + st_array].select_dtypes(include='float64').gt(0).sum(axis=1)
                pairs['max_stz'] = pairs[['max_precip'] + st_array].max(axis=1)
                pairs['iscentre'] = np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz'] == pairs['max_precip']] = 1
                pairs = pairs[pairs.iscentre == 1]
                pairs = pairs[pairs.COUNT >= no_field_stations]

                pairs['RE'] = pairs[std_array].sum(axis=1) / pairs[['max_precip'] + st_array].sum(axis=1)
                original_pairs['RE'] = pairs['RE']
                RE_list.append(original_pairs['RE'])
                pairs_list_gauge_Tdew_matched.append(pairs.copy())
            else:
                pairs_list_gauge_Tdew_matched.append(list())
                RE_list.append(list())

        else:
            pairs_list_gauge_Tdew_matched.append(list())
            events_list.append(list())
            event_dates_list.append(list())
            RE_list.append(list())

    return pairs_list_gauge_Tdew_matched

def create_pairs_list_radar_Tdew(Radar_data_precip, Data_all, selected_stations, xloc_list, yloc_list):
    """Exact copy from original notebook for pairs_list_radar_Tdew - updated to use external inputs"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    # Use externally provided data instead of loading internally
    # Radar_data_precip, Data_all, selected_stations are now parameters

    # Exact copy of original notebook code
    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def find_missing_dates(array):
        datez = pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array = pd.DataFrame({"DateTime": datez})
        full_array = full_array.set_index('DateTime')
        full_array['r'] = array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    temperature = 'Tdew'
    no_field_stations = 5
    field_radius = 60

    pairs_list_radar_Tdew = list()
    station_list_no = list()
    events_list = list()
    event_dates_list = list()
    RE_list = list()

    for st in range(len(selected_stations)):
        print(st)

        Data_resampled = Radar_data_precip[st].copy()
        if len(Data_resampled) > 0:
            missed_dates = find_missing_dates(Data_resampled)
            Data_resampled = create_full_dates(Data_resampled)
            Data_resampled[Data_resampled < 0] = 0
            Data_resampled_mask = Data_resampled + Data_resampled.shift(periods=1) + Data_resampled.shift(periods=2) + Data_resampled.shift(periods=3) + Data_resampled.shift(periods=4) + Data_resampled.shift(periods=5)
            # Data_resampled_mask = Data_resampled_mask[Data_resampled_mask.notna()]
            Data_resampled_mask[Data_resampled_mask > 0] = 1

            Data_resampled_5hr_filled_gap_by_one = Data_resampled + Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one = Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]

            events, event_dates = splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']), np.asarray(Data_resampled_5hr_filled_gap_by_one.index))

            events_list.append(events)
            event_dates_list.append(event_dates)
            date_temp = list()
            precip_temp = list()
            for e in range(len(events)):
                max_index = np.where(np.asarray(events[e]) == np.max(events[e]))[0][0]
                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            pairs = pd.DataFrame({'max_precip': precip_temp})
            pairs['DateTime'] = date_temp
            pairs = pairs.set_index(pairs['DateTime'])

            t_span = 12
            temp_data = Data_all[st][temperature].copy()
            pairs['temp_moment'] = temp_data
            df = temp_data
            pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
            pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']

            sstt = 0
            st_array = list()
            std_array = list()
            for sta in range(len(selected_stations)):
                if sta != st:
                    sstt = sstt + 1
                    if calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st]) <= field_radius and len(Radar_data_precip[sta]) > 0:
                        pairs['st' + str(sstt)] = Radar_data_precip[sta]
                        pairs['std' + str(sstt)] = Radar_data_precip[sta] * calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st])
                    else:
                        pairs['st' + str(sstt)] = 0
                        pairs['std' + str(sstt)] = 0
                    st_array.append('st' + str(sstt))
                    std_array.append('std' + str(sstt))

            if len(pairs) > 0:
                station_list_no.append(st)
                original_pairs = pairs.copy()
                pairs['COUNT'] = pairs[['max_precip'] + st_array].gt(0).sum(axis=1)
                pairs['max_stz'] = pairs[['max_precip'] + st_array].max(axis=1)
                pairs['iscentre'] = np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz'] == pairs['max_precip']] = 1
                pairs = pairs[pairs.iscentre == 1]
                pairs = pairs[pairs.COUNT >= no_field_stations]

                pairs['RE'] = pairs[std_array].sum(axis=1) / pairs[['max_precip'] + st_array].sum(axis=1)
                original_pairs['RE'] = pairs['RE']
                RE_list.append(original_pairs['RE'])
                pairs_list_radar_Tdew.append(pairs.copy())
            else:
                pairs_list_radar_Tdew.append(list())
                RE_list.append(list())

        else:
            pairs_list_radar_Tdew.append(list())
            events_list.append(list())
            event_dates_list.append(list())
            RE_list.append(list())

    return pairs_list_radar_Tdew

def create_pairs_list_radar_Tdew_matched(Radar_data_precip_matched, Data_all, selected_stations, xloc_list, yloc_list):
    """Exact copy from original notebook for pairs_list_radar_Tdew_matched - updated to use external inputs"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    # Use externally provided data instead of loading internally
    # Radar_data_precip_matched, Data_all, selected_stations are now parameters

    # Exact copy of original notebook code
    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def find_missing_dates(array):
        datez = pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array = pd.DataFrame({"DateTime": datez})
        full_array = full_array.set_index('DateTime')
        full_array['r'] = array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    temperature = 'Tdew'
    no_field_stations = 5
    field_radius = 60

    pairs_list_radar_Tdew_matched = list()
    station_list_no = list()
    events_list = list()
    event_dates_list = list()
    RE_list = list()

    for st in range(len(selected_stations)):
        print(st)

        Data_resampled = Radar_data_precip_matched[st].copy()
        if len(Data_resampled) > 0:
            missed_dates = find_missing_dates(Data_resampled)
            Data_resampled = create_full_dates(Data_resampled)
            Data_resampled[Data_resampled < 0] = 0
            Data_resampled_mask = Data_resampled + Data_resampled.shift(periods=1) + Data_resampled.shift(periods=2) + Data_resampled.shift(periods=3) + Data_resampled.shift(periods=4) + Data_resampled.shift(periods=5)
            # Data_resampled_mask = Data_resampled_mask[Data_resampled_mask.notna()]
            Data_resampled_mask[Data_resampled_mask > 0] = 1

            Data_resampled_5hr_filled_gap_by_one = Data_resampled + Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one = Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]

            events, event_dates = splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']), np.asarray(Data_resampled_5hr_filled_gap_by_one.index))

            events_list.append(events)
            event_dates_list.append(event_dates)
            date_temp = list()
            precip_temp = list()
            for e in range(len(events)):
                max_index = np.where(np.asarray(events[e]) == np.max(events[e]))[0][0]
                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            pairs = pd.DataFrame({'max_precip': precip_temp})
            pairs['DateTime'] = date_temp
            pairs = pairs.set_index(pairs['DateTime'])

            t_span = 12
            temp_data = Data_all[st][temperature].copy()
            pairs['temp_moment'] = temp_data
            df = temp_data
            pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
            pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']

            sstt = 0
            st_array = list()
            std_array = list()
            for sta in range(len(selected_stations)):
                if sta != st:
                    sstt = sstt + 1
                    if calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st]) <= field_radius and len(Radar_data_precip_matched[sta]) > 0:
                        pairs['st' + str(sstt)] = Radar_data_precip_matched[sta]
                        pairs['std' + str(sstt)] = Radar_data_precip_matched[sta] * calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st])
                    else:
                        pairs['st' + str(sstt)] = 0
                        pairs['std' + str(sstt)] = 0
                    st_array.append('st' + str(sstt))
                    std_array.append('std' + str(sstt))

            if len(pairs) > 0:
                station_list_no.append(st)
                original_pairs = pairs.copy()
                pairs['COUNT'] = pairs[['max_precip']+st_array].gt(0).sum(axis=1)
                pairs['max_stz'] = pairs[['max_precip'] + st_array].max(axis=1)
                pairs['iscentre'] = np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz'] == pairs['max_precip']] = 1
                pairs = pairs[pairs.iscentre == 1]
                pairs = pairs[pairs.COUNT >= no_field_stations]

                pairs['RE'] = pairs[std_array].sum(axis=1) / pairs[['max_precip'] + st_array].sum(axis=1)
                original_pairs['RE'] = pairs['RE']
                RE_list.append(original_pairs['RE'])
                pairs_list_radar_Tdew_matched.append(pairs.copy())
            else:
                pairs_list_radar_Tdew_matched.append(list())
                RE_list.append(list())

        else:
            pairs_list_radar_Tdew_matched.append(list())
            events_list.append(list())
            event_dates_list.append(list())
            RE_list.append(list())

    return pairs_list_radar_Tdew_matched

def create_pairs_list_radar_Tair(Radar_data_precip, Data_all, selected_stations, xloc_list, yloc_list):
    """Exact copy from original notebook for pairs_list_radar_Tair - updated to use external inputs"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    # Use externally provided data instead of loading internally
    # Radar_data_precip, Data_all, selected_stations are now parameters

    # Exact copy of original notebook code
    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def find_missing_dates(array):
        datez = pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array = pd.DataFrame({"DateTime": datez})
        full_array = full_array.set_index('DateTime')
        full_array['r'] = array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    temperature = 'Tair'
    no_field_stations = 5
    field_radius = 60

    pairs_list_radar_Tair = list()
    station_list_no = list()
    events_list = list()
    event_dates_list = list()
    RE_list = list()

    for st in range(len(selected_stations)):
        print(st)

        Data_resampled = Radar_data_precip[st].copy()
        if len(Data_resampled) > 0:
            missed_dates = find_missing_dates(Data_resampled)
            Data_resampled = create_full_dates(Data_resampled)
            Data_resampled[Data_resampled < 0] = 0
            Data_resampled_mask = Data_resampled + Data_resampled.shift(periods=1) + Data_resampled.shift(periods=2) + Data_resampled.shift(periods=3) + Data_resampled.shift(periods=4) + Data_resampled.shift(periods=5)
            # Data_resampled_mask = Data_resampled_mask[Data_resampled_mask.notna()]
            Data_resampled_mask[Data_resampled_mask > 0] = 1

            Data_resampled_5hr_filled_gap_by_one = Data_resampled + Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one = Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]

            events, event_dates = splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']), np.asarray(Data_resampled_5hr_filled_gap_by_one.index))

            events_list.append(events)
            event_dates_list.append(event_dates)
            date_temp = list()
            precip_temp = list()
            for e in range(len(events)):
                max_index = np.where(np.asarray(events[e]) == np.max(events[e]))[0][0]
                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            pairs = pd.DataFrame({'max_precip': precip_temp})
            pairs['DateTime'] = date_temp
            pairs = pairs.set_index(pairs['DateTime'])

            t_span = 12
            temp_data = Data_all[st][temperature].copy()
            pairs['temp_moment'] = temp_data
            df = temp_data
            pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
            pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']

            sstt = 0
            st_array = list()
            std_array = list()
            for sta in range(len(selected_stations)):
                if sta != st:
                    sstt = sstt + 1
                    if calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st]) <= field_radius and len(Radar_data_precip[sta]) > 0:
                        pairs['st' + str(sstt)] = Radar_data_precip[sta]
                        pairs['std' + str(sstt)] = Radar_data_precip[sta] * calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st])
                    else:
                        pairs['st' + str(sstt)] = 0
                        pairs['std' + str(sstt)] = 0
                    st_array.append('st' + str(sstt))
                    std_array.append('std' + str(sstt))

            if len(pairs) > 0:
                station_list_no.append(st)
                original_pairs = pairs.copy()
                pairs['COUNT'] = pairs[['max_precip'] + st_array].gt(0).sum(axis=1)
                pairs['max_stz'] = pairs[['max_precip'] + st_array].max(axis=1)
                pairs['iscentre'] = np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz'] == pairs['max_precip']] = 1
                pairs = pairs[pairs.iscentre == 1]
                pairs = pairs[pairs.COUNT >= no_field_stations]

                pairs['RE'] = pairs[std_array].sum(axis=1) / pairs[['max_precip'] + st_array].sum(axis=1)
                original_pairs['RE'] = pairs['RE']
                RE_list.append(original_pairs['RE'])
                pairs_list_radar_Tair.append(pairs.copy())
            else:
                pairs_list_radar_Tair.append(list())
                RE_list.append(list())

        else:
            pairs_list_radar_Tair.append(list())
            events_list.append(list())
            event_dates_list.append(list())
            RE_list.append(list())

    return pairs_list_radar_Tair

def create_pairs_list_radar_Tair_masked(Radar_data_precip_masked, Data_all, selected_stations, xloc_list, yloc_list):
    """Exact copy from original notebook for pairs_list_radar_Tair_masked - updated to use external inputs"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    # Use externally provided data instead of loading internally
    # Radar_data_precip_masked, Data_all, selected_stations are now parameters

    # Exact copy of original notebook code
    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def find_missing_dates(array):
        datez = pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array = pd.DataFrame({"DateTime": datez})
        full_array = full_array.set_index('DateTime')
        full_array['r'] = array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    temperature = 'Tair'
    no_field_stations_masked = 5
    field_radius_masked = 60

    pairs_list_radar_Tair_masked = list()
    station_list_no = list()
    events_list = list()
    event_dates_list = list()
    RE_list = list()

    for st in range(len(selected_stations)):
        print(st)

        Data_resampled = Radar_data_precip_masked[st].copy()
        if len(Data_resampled) > 0:
            missed_dates = find_missing_dates(Data_resampled)
            Data_resampled = create_full_dates(Data_resampled)
            Data_resampled[Data_resampled < 0] = 0
            Data_resampled_mask = Data_resampled + Data_resampled.shift(periods=1) + Data_resampled.shift(periods=2) + Data_resampled.shift(periods=3) + Data_resampled.shift(periods=4) + Data_resampled.shift(periods=5)
            Data_resampled_mask[Data_resampled_mask > 0] = 1

            Data_resampled_5hr_filled_gap_by_one = Data_resampled + Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one = Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]

            events, event_dates = splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']), np.asarray(Data_resampled_5hr_filled_gap_by_one.index))

            events_list.append(events)
            event_dates_list.append(event_dates)
            date_temp = list()
            precip_temp = list()
            for e in range(len(events)):
                max_index = np.where(np.asarray(events[e]) == np.max(events[e]))[0][0]
                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            pairs = pd.DataFrame({'max_precip': precip_temp})
            pairs['DateTime'] = date_temp
            pairs = pairs.set_index(pairs['DateTime'])

            t_span = 12
            temp_data = Data_all[st][temperature].copy()
            pairs['temp_moment'] = temp_data
            df = temp_data
            pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
            pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']

            sstt = 0
            st_array = list()
            std_array = list()
            for sta in range(len(selected_stations)):
                if sta != st:
                    sstt = sstt + 1
                    if calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st]) <= field_radius_masked and len(Radar_data_precip_masked[sta]) > 0:
                        pairs['st' + str(sstt)] = Radar_data_precip_masked[sta]
                        pairs['std' + str(sstt)] = Radar_data_precip_masked[sta] * calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st])
                    else:
                        pairs['st' + str(sstt)] = 0
                        pairs['std' + str(sstt)] = 0
                    st_array.append('st' + str(sstt))
                    std_array.append('std' + str(sstt))

            if len(pairs) > 0:
                station_list_no.append(st)
                original_pairs = pairs.copy()
                pairs['COUNT'] = pairs[['max_precip'] + st_array].select_dtypes(include='float64').gt(0).sum(axis=1)
                pairs['max_stz'] = pairs[['max_precip'] + st_array].max(axis=1)
                pairs['iscentre'] = np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz'] == pairs['max_precip']] = 1
                pairs = pairs[pairs.iscentre == 1]
                pairs = pairs[pairs.COUNT >= no_field_stations_masked]

                pairs['RE'] = pairs[std_array].sum(axis=1) / pairs[['max_precip'] + st_array].sum(axis=1)
                original_pairs['RE'] = pairs['RE']
                RE_list.append(original_pairs['RE'])
                pairs_list_radar_Tair_masked.append(pairs.copy())
            else:
                pairs_list_radar_Tair_masked.append(list())
                RE_list.append(list())

        else:
            pairs_list_radar_Tair_masked.append(list())
            events_list.append(list())
            event_dates_list.append(list())
            RE_list.append(list())

    return pairs_list_radar_Tair_masked

def create_pairs_list_radar_Tair_masked_th01(Radar_data_precip_masked_th01, Data_all, selected_stations, xloc_list, yloc_list):
    """Exact copy from original notebook for pairs_list_radar_Tair_masked_th01 - updated to use external inputs"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    # Use externally provided data instead of loading internally
    # Radar_data_precip_masked_th01, Data_all, selected_stations are now parameters

    # Exact copy of original notebook code
    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def find_missing_dates(array):
        datez = pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array = pd.DataFrame({"DateTime": datez})
        full_array = full_array.set_index('DateTime')
        full_array['r'] = array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    temperature = 'Tair'
    no_field_stations_masked_th01 = 5
    field_radius_masked_th01 = 60

    pairs_list_radar_Tair_masked_th01 = list()
    station_list_no = list()
    events_list = list()
    event_dates_list = list()
    RE_list = list()

    for st in range(len(selected_stations)):
        print(st)

        Data_resampled = Radar_data_precip_masked_th01[st].copy()
        if len(Data_resampled) > 0:
            missed_dates = find_missing_dates(Data_resampled)
            Data_resampled = create_full_dates(Data_resampled)
            Data_resampled[Data_resampled < 0] = 0
            Data_resampled_mask = Data_resampled + Data_resampled.shift(periods=1) + Data_resampled.shift(periods=2) + Data_resampled.shift(periods=3) + Data_resampled.shift(periods=4) + Data_resampled.shift(periods=5)
            Data_resampled_mask[Data_resampled_mask > 0] = 1

            Data_resampled_5hr_filled_gap_by_one = Data_resampled + Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one = Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]

            events, event_dates = splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']), np.asarray(Data_resampled_5hr_filled_gap_by_one.index))

            events_list.append(events)
            event_dates_list.append(event_dates)
            date_temp = list()
            precip_temp = list()
            for e in range(len(events)):
                max_index = np.where(np.asarray(events[e]) == np.max(events[e]))[0][0]
                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            pairs = pd.DataFrame({'max_precip': precip_temp})
            pairs['DateTime'] = date_temp
            pairs = pairs.set_index(pairs['DateTime'])

            t_span = 12
            temp_data = Data_all[st][temperature].copy()
            pairs['temp_moment'] = temp_data
            df = temp_data
            pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
            pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']

            sstt = 0
            st_array = list()
            std_array = list()
            for sta in range(len(selected_stations)):
                if sta != st:
                    sstt = sstt + 1
                    if calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st]) <= field_radius_masked_th01 and len(Radar_data_precip_masked_th01[sta]) > 0:
                        pairs['st' + str(sstt)] = Radar_data_precip_masked_th01[sta]
                        pairs['std' + str(sstt)] = Radar_data_precip_masked_th01[sta] * calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st])
                    else:
                        pairs['st' + str(sstt)] = 0
                        pairs['std' + str(sstt)] = 0
                    st_array.append('st' + str(sstt))
                    std_array.append('std' + str(sstt))

            if len(pairs) > 0:
                station_list_no.append(st)
                original_pairs = pairs.copy()
                pairs['COUNT'] = pairs[['max_precip'] + st_array].select_dtypes(include='float64').gt(0).sum(axis=1)
                pairs['max_stz'] = pairs[['max_precip'] + st_array].max(axis=1)
                pairs['iscentre'] = np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz'] == pairs['max_precip']] = 1
                pairs = pairs[pairs.iscentre == 1]
                pairs = pairs[pairs.COUNT >= no_field_stations_masked_th01]

                pairs['RE'] = pairs[std_array].sum(axis=1) / pairs[['max_precip'] + st_array].sum(axis=1)
                original_pairs['RE'] = pairs['RE']
                RE_list.append(original_pairs['RE'])
                pairs_list_radar_Tair_masked_th01.append(pairs.copy())
            else:
                pairs_list_radar_Tair_masked_th01.append(list())
                RE_list.append(list())

        else:
            pairs_list_radar_Tair_masked_th01.append(list())
            events_list.append(list())
            event_dates_list.append(list())
            RE_list.append(list())

    return pairs_list_radar_Tair_masked_th01

def create_pairs_list_radar_Tdew_masked(Radar_data_precip_masked, Data_all, selected_stations, xloc_list, yloc_list):
    """Exact copy from original notebook for pairs_list_radar_Tdew_masked - updated to use external inputs"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    # Use externally provided data instead of loading internally
    # Radar_data_precip_masked, Data_all, selected_stations are now parameters

    # Exact copy of original notebook code
    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def find_missing_dates(array):
        datez = pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array = pd.DataFrame({"DateTime": datez})
        full_array = full_array.set_index('DateTime')
        full_array['r'] = array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    temperature = 'Tdew'
    no_field_stations_masked = 5
    field_radius_masked = 60

    pairs_list_radar_Tdew_masked = list()
    station_list_no = list()
    events_list = list()
    event_dates_list = list()
    RE_list = list()

    for st in range(len(selected_stations)):
        print(st)

        Data_resampled = Radar_data_precip_masked[st].copy()
        if len(Data_resampled) > 0:
            missed_dates = find_missing_dates(Data_resampled)
            Data_resampled = create_full_dates(Data_resampled)
            Data_resampled[Data_resampled < 0] = 0
            Data_resampled_mask = Data_resampled + Data_resampled.shift(periods=1) + Data_resampled.shift(periods=2) + Data_resampled.shift(periods=3) + Data_resampled.shift(periods=4) + Data_resampled.shift(periods=5)
            Data_resampled_mask[Data_resampled_mask > 0] = 1

            Data_resampled_5hr_filled_gap_by_one = Data_resampled + Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one = Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]

            events, event_dates = splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']), np.asarray(Data_resampled_5hr_filled_gap_by_one.index))

            events_list.append(events)
            event_dates_list.append(event_dates)
            date_temp = list()
            precip_temp = list()
            for e in range(len(events)):
                max_index = np.where(np.asarray(events[e]) == np.max(events[e]))[0][0]
                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            pairs = pd.DataFrame({'max_precip': precip_temp})
            pairs['DateTime'] = date_temp
            pairs = pairs.set_index(pairs['DateTime'])

            t_span = 12
            temp_data = Data_all[st][temperature].copy()
            pairs['temp_moment'] = temp_data
            df = temp_data
            pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
            pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']

            sstt = 0
            st_array = list()
            std_array = list()
            for sta in range(len(selected_stations)):
                if sta != st:
                    sstt = sstt + 1
                    if calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st]) <= field_radius_masked and len(Radar_data_precip_masked[sta]) > 0:
                        pairs['st' + str(sstt)] = Radar_data_precip_masked[sta]
                        pairs['std' + str(sstt)] = Radar_data_precip_masked[sta] * calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st])
                    else:
                        pairs['st' + str(sstt)] = 0
                        pairs['std' + str(sstt)] = 0
                    st_array.append('st' + str(sstt))
                    std_array.append('std' + str(sstt))

            if len(pairs) > 0:
                station_list_no.append(st)
                original_pairs = pairs.copy()
                pairs['COUNT'] = pairs[['max_precip'] + st_array].select_dtypes(include='float64').gt(0).sum(axis=1)
                pairs['max_stz'] = pairs[['max_precip'] + st_array].max(axis=1)
                pairs['iscentre'] = np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz'] == pairs['max_precip']] = 1
                pairs = pairs[pairs.iscentre == 1]
                pairs = pairs[pairs.COUNT >= no_field_stations_masked]

                pairs['RE'] = pairs[std_array].sum(axis=1) / pairs[['max_precip'] + st_array].sum(axis=1)
                original_pairs['RE'] = pairs['RE']
                RE_list.append(original_pairs['RE'])
                pairs_list_radar_Tdew_masked.append(pairs.copy())
            else:
                pairs_list_radar_Tdew_masked.append(list())
                RE_list.append(list())

        else:
            pairs_list_radar_Tdew_masked.append(list())
            events_list.append(list())
            event_dates_list.append(list())
            RE_list.append(list())

    return pairs_list_radar_Tdew_masked

def create_pairs_list_radar_Tdew_masked_th01(Radar_data_precip_masked_th01, Data_all, selected_stations, xloc_list, yloc_list):
    """Exact copy from original notebook for pairs_list_radar_Tdew_masked_th01 - updated to use external inputs"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    # Use externally provided data instead of loading internally
    # Radar_data_precip_masked_th01, Data_all, selected_stations are now parameters

    # Exact copy of original notebook code
    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def find_missing_dates(array):
        datez = pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array = pd.DataFrame({"DateTime": datez})
        full_array = full_array.set_index('DateTime')
        full_array['r'] = array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    temperature = 'Tdew'
    no_field_stations_masked_th01 = 5
    field_radius_masked_th01 = 60

    pairs_list_radar_Tdew_masked_th01 = list()
    station_list_no = list()
    events_list = list()
    event_dates_list = list()
    RE_list = list()

    for st in range(len(selected_stations)):
        print(st)

        Data_resampled = Radar_data_precip_masked_th01[st].copy()
        if len(Data_resampled) > 0:
            missed_dates = find_missing_dates(Data_resampled)
            Data_resampled = create_full_dates(Data_resampled)
            Data_resampled[Data_resampled < 0] = 0
            Data_resampled_mask = Data_resampled + Data_resampled.shift(periods=1) + Data_resampled.shift(periods=2) + Data_resampled.shift(periods=3) + Data_resampled.shift(periods=4) + Data_resampled.shift(periods=5)
            Data_resampled_mask[Data_resampled_mask > 0] = 1

            Data_resampled_5hr_filled_gap_by_one = Data_resampled + Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one = Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]

            events, event_dates = splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']), np.asarray(Data_resampled_5hr_filled_gap_by_one.index))

            events_list.append(events)
            event_dates_list.append(event_dates)
            date_temp = list()
            precip_temp = list()
            for e in range(len(events)):
                max_index = np.where(np.asarray(events[e]) == np.max(events[e]))[0][0]
                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            pairs = pd.DataFrame({'max_precip': precip_temp})
            pairs['DateTime'] = date_temp
            pairs = pairs.set_index(pairs['DateTime'])

            t_span = 12
            temp_data = Data_all[st][temperature].copy()
            pairs['temp_moment'] = temp_data
            df = temp_data
            pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
            pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']

            sstt = 0
            st_array = list()
            std_array = list()
            for sta in range(len(selected_stations)):
                if sta != st:
                    sstt = sstt + 1
                    if calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st]) <= field_radius_masked_th01 and len(Radar_data_precip_masked_th01[sta]) > 0:
                        pairs['st' + str(sstt)] = Radar_data_precip_masked_th01[sta]
                        pairs['std' + str(sstt)] = Radar_data_precip_masked_th01[sta] * calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st])
                    else:
                        pairs['st' + str(sstt)] = 0
                        pairs['std' + str(sstt)] = 0
                    st_array.append('st' + str(sstt))
                    std_array.append('std' + str(sstt))

            if len(pairs) > 0:
                station_list_no.append(st)
                original_pairs = pairs.copy()
                pairs['COUNT'] = pairs[['max_precip'] + st_array].select_dtypes(include='float64').gt(0).sum(axis=1)
                pairs['max_stz'] = pairs[['max_precip'] + st_array].max(axis=1)
                pairs['iscentre'] = np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz'] == pairs['max_precip']] = 1
                pairs = pairs[pairs.iscentre == 1]
                pairs = pairs[pairs.COUNT >= no_field_stations_masked_th01]

                pairs['RE'] = pairs[std_array].sum(axis=1) / pairs[['max_precip'] + st_array].sum(axis=1)
                original_pairs['RE'] = pairs['RE']
                RE_list.append(original_pairs['RE'])
                pairs_list_radar_Tdew_masked_th01.append(pairs.copy())
            else:
                pairs_list_radar_Tdew_masked_th01.append(list())
                RE_list.append(list())

        else:
            pairs_list_radar_Tdew_masked_th01.append(list())
            events_list.append(list())
            event_dates_list.append(list())
            RE_list.append(list())

    return pairs_list_radar_Tdew_masked_th01

def create_pairs_list_radar_Tair_matched(Radar_data_precip_matched, Data_all, selected_stations, xloc_list, yloc_list):
    """Exact copy from original notebook for pairs_list_radar_Tair_matched - updated to use external inputs"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    # Use externally provided data instead of loading internally
    # Radar_data_precip_matched, Data_all, selected_stations are now parameters

    # Exact copy of original notebook code
    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def find_missing_dates(array):
        datez = pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array = pd.DataFrame({"DateTime": datez})
        full_array = full_array.set_index('DateTime')
        full_array['r'] = array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    temperature = 'Tair'
    no_field_stations = 5
    field_radius = 60

    pairs_list_radar_Tair_matched = list()
    station_list_no = list()
    events_list = list()
    event_dates_list = list()
    RE_list = list()

    for st in range(len(selected_stations)):
        print(st)

        Data_resampled = Radar_data_precip_matched[st].copy()
        if len(Data_resampled) > 0:
            missed_dates = find_missing_dates(Data_resampled)
            Data_resampled = create_full_dates(Data_resampled)
            Data_resampled[Data_resampled < 0] = 0
            Data_resampled_mask = Data_resampled + Data_resampled.shift(periods=1) + Data_resampled.shift(periods=2) + Data_resampled.shift(periods=3) + Data_resampled.shift(periods=4) + Data_resampled.shift(periods=5)
            # Data_resampled_mask = Data_resampled_mask[Data_resampled_mask.notna()]
            Data_resampled_mask[Data_resampled_mask > 0] = 1

            Data_resampled_5hr_filled_gap_by_one = Data_resampled + Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one = Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]

            events, event_dates = splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']), np.asarray(Data_resampled_5hr_filled_gap_by_one.index))

            events_list.append(events)
            event_dates_list.append(event_dates)
            date_temp = list()
            precip_temp = list()
            for e in range(len(events)):
                max_index = np.where(np.asarray(events[e]) == np.max(events[e]))[0][0]
                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            pairs = pd.DataFrame({'max_precip': precip_temp})
            pairs['DateTime'] = date_temp
            pairs = pairs.set_index(pairs['DateTime'])

            t_span = 12
            temp_data = Data_all[st][temperature].copy()
            pairs['temp_moment'] = temp_data
            df = temp_data
            pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
            pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']

            sstt = 0
            st_array = list()
            std_array = list()
            for sta in range(len(selected_stations)):
                if sta != st:
                    sstt = sstt + 1
                    if calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st]) <= field_radius and len(Radar_data_precip_matched[sta]) > 0:
                        pairs['st' + str(sstt)] = Radar_data_precip_matched[sta]
                        pairs['std' + str(sstt)] = Radar_data_precip_matched[sta] * calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st])
                    else:
                        pairs['st' + str(sstt)] = 0
                        pairs['std' + str(sstt)] = 0
                    st_array.append('st' + str(sstt))
                    std_array.append('std' + str(sstt))

            if len(pairs) > 0:
                station_list_no.append(st)
                original_pairs = pairs.copy()
                pairs['COUNT'] = pairs[['max_precip']+st_array].gt(0).sum(axis=1)
                pairs['max_stz'] = pairs[['max_precip'] + st_array].max(axis=1)
                pairs['iscentre'] = np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz'] == pairs['max_precip']] = 1
                pairs = pairs[pairs.iscentre == 1]
                pairs = pairs[pairs.COUNT >= no_field_stations]

                pairs['RE'] = pairs[std_array].sum(axis=1) / pairs[['max_precip'] + st_array].sum(axis=1)
                original_pairs['RE'] = pairs['RE']
                RE_list.append(original_pairs['RE'])
                pairs_list_radar_Tair_matched.append(pairs.copy())
            else:
                pairs_list_radar_Tair_matched.append(list())
                RE_list.append(list())

        else:
            pairs_list_radar_Tair_matched.append(list())
            events_list.append(list())
            event_dates_list.append(list())
            RE_list.append(list())

    return pairs_list_radar_Tair_matched

def create_pairs_list_radar_RH(Radar_data_precip, Data_all, selected_stations, xloc_list, yloc_list):
    """Exact copy from original notebook for pairs_list_radar_RH - updated to use external inputs"""
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    # Use externally provided data instead of loading internally
    # Radar_data_precip, Data_all, selected_stations are now parameters

    # Exact copy of original notebook code
    def create_full_dates(Data_resampled):
        datez = pd.date_range(start=Data_resampled.index[0], end=Data_resampled.index[-1], freq="H")
        df = pd.DataFrame({'DateTime': datez})
        df = df.set_index('DateTime')
        df[''] = Data_resampled
        df[df.isna()] = 0
        return df

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    def find_missing_dates(array):
        datez = pd.date_range(start=array.index[0], end=array.index[-1], freq="H")
        full_array = pd.DataFrame({"DateTime": datez})
        full_array = full_array.set_index('DateTime')
        full_array['r'] = array
        return np.asarray(full_array[full_array['r'].isna()].index)

    def splitter(array,dates):
        df=pd.DataFrame({"value":array,"DateTime":dates})
        df=df.set_index('DateTime')

        datez=pd.date_range(start=dates[0], end=dates[-1], freq="H")
        df0=pd.DataFrame({'DateTime':datez})
        df0=df0.set_index('DateTime')
        df0['value']=df.value
        array=np.asarray(df0.value)
        dates=np.asarray(df0.index)

        listoflists=list()
        listoflists_dates=list()
        precipfinder=0
        i=0
        while i < len(array):
            j=0
            single_list=list()
            single_list_dates=list()
            if i+j<=len(array)-1:
                while array[i+j]>0:
                    precipfinder=1
                    single_list.append(array[i+j]-1)    ### this minus one is for adding this before
                    single_list_dates.append(dates[i+j])
                    j=j+1
                    if i+j==len(array):
                        break

                if precipfinder==1:
                    listoflists.append(single_list)
                    listoflists_dates.append(single_list_dates)
                    single_list=list()
                    single_list_dates=list()
                    precipfinder=0
                    i=i+j
                    j=0
                else:
                    i=i+1
        return listoflists,listoflists_dates

    temperature = 'RH'
    no_field_stations = 5
    field_radius = 60

    pairs_list_radar_RH = list()
    station_list_no = list()
    events_list = list()
    event_dates_list = list()
    RE_list = list()

    for st in range(len(selected_stations)):
        print(st)

        Data_resampled = Radar_data_precip[st].copy()
        if len(Data_resampled) > 0:
            missed_dates = find_missing_dates(Data_resampled)
            Data_resampled = create_full_dates(Data_resampled)
            Data_resampled[Data_resampled < 0] = 0
            Data_resampled_mask = Data_resampled + Data_resampled.shift(periods=1) + Data_resampled.shift(periods=2) + Data_resampled.shift(periods=3) + Data_resampled.shift(periods=4) + Data_resampled.shift(periods=5)
            # Data_resampled_mask = Data_resampled_mask[Data_resampled_mask.notna()]
            Data_resampled_mask[Data_resampled_mask > 0] = 1

            Data_resampled_5hr_filled_gap_by_one = Data_resampled + Data_resampled_mask
            Data_resampled_5hr_filled_gap_by_one = Data_resampled_5hr_filled_gap_by_one[Data_resampled_5hr_filled_gap_by_one.notna()]

            events, event_dates = splitter(np.asarray(Data_resampled_5hr_filled_gap_by_one['']), np.asarray(Data_resampled_5hr_filled_gap_by_one.index))

            events_list.append(events)
            event_dates_list.append(event_dates)
            date_temp = list()
            precip_temp = list()
            for e in range(len(events)):
                max_index = np.where(np.asarray(events[e]) == np.max(events[e]))[0][0]
                date_temp.append(event_dates[e][max_index])
                precip_temp.append(events[e][max_index])

            pairs = pd.DataFrame({'max_precip': precip_temp})
            pairs['DateTime'] = date_temp
            pairs = pairs.set_index(pairs['DateTime'])

            t_span = 12
            temp_data = Data_all[st][temperature].copy()
            pairs['temp_moment'] = temp_data
            df = temp_data
            pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
            pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
            pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']

            sstt = 0
            st_array = list()
            std_array = list()
            for sta in range(len(selected_stations)):
                if sta != st:
                    sstt = sstt + 1
                    if calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st]) <= field_radius and len(Radar_data_precip[sta]) > 0:
                        pairs['st' + str(sstt)] = Radar_data_precip[sta]
                        pairs['std' + str(sstt)] = Radar_data_precip[sta] * calc_distance(yloc_list[sta], xloc_list[sta], yloc_list[st], xloc_list[st])
                    else:
                        pairs['st' + str(sstt)] = 0
                        pairs['std' + str(sstt)] = 0
                    st_array.append('st' + str(sstt))
                    std_array.append('std' + str(sstt))

            if len(pairs) > 0:
                station_list_no.append(st)
                original_pairs = pairs.copy()
                pairs['COUNT'] = pairs[['max_precip'] + st_array].gt(0).sum(axis=1)
                pairs['max_stz'] = pairs[['max_precip'] + st_array].max(axis=1)
                pairs['iscentre'] = np.zeros(len(pairs))
                pairs['iscentre'][pairs['max_stz'] == pairs['max_precip']] = 1
                pairs = pairs[pairs.iscentre == 1]
                pairs = pairs[pairs.COUNT >= no_field_stations]

                pairs['RE'] = pairs[std_array].sum(axis=1) / pairs[['max_precip'] + st_array].sum(axis=1)
                original_pairs['RE'] = pairs['RE']
                RE_list.append(original_pairs['RE'])
                pairs_list_radar_RH.append(pairs.copy())
            else:
                pairs_list_radar_RH.append(list())
                RE_list.append(list())

        else:
            pairs_list_radar_RH.append(list())
            events_list.append(list())
            event_dates_list.append(list())
            RE_list.append(list())

    return pairs_list_radar_RH

# ==============================================================================
# END OF EXACT COPY FUNCTIONS
# ==============================================================================

def print_data_summary(data_list, name, data_type="series"):
    """
    Print comprehensive summary of data list variables.

    Parameters:
    -----------
    data_list : list
        List of data to summarize
    name : str
        Name of the variable for display
    data_type : str
        Type of data ("series", "dataframe", "pairs")
    """
    print(f"\n📊 {name} Summary:")
    print(f"├── Total stations processed: {len(data_list)}")

    if data_type == "series":
        successful = len([d for d in data_list if len(d) > 0 and not (isinstance(d, pd.Series) and d.empty)])
        empty = len([d for d in data_list if len(d) == 0 or (isinstance(d, pd.Series) and d.empty)])

        print(f"├── Successfully processed: {successful}")
        print(f"└── Empty datasets: {empty}")

        # Show info about first non-empty dataset
        for i, data in enumerate(data_list):
            if len(data) > 0 and isinstance(data, pd.Series) and not data.empty:
                print(f"\n📋 First non-empty dataset (station {i}):")
                print(f"├── Shape: {data.shape}")
                print(f"├── Date range: {data.index.min()} to {data.index.max()}")
                print(f"├── Mean precipitation: {data.mean():.2f} mm/hr")
                print(f"└── Max precipitation: {data.max():.2f} mm/hr")
                break

    elif data_type == "dataframe":
        successful = len([d for d in data_list if not d.empty]) if all(hasattr(d, 'empty') for d in data_list) else len([d for d in data_list if len(d) > 0])
        empty = len(data_list) - successful

        print(f"├── Successfully processed: {successful}")
        print(f"└── Empty datasets: {empty}")

        # Show info about first non-empty dataset
        for i, data in enumerate(data_list):
            if hasattr(data, 'empty') and not data.empty:
                print(f"\n📋 First non-empty dataset (station {i}):")
                print(f"├── Shape: {data.shape}")
                if hasattr(data.index, 'min'):
                    print(f"├── Date range: {data.index.min()} to {data.index.max()}")
                print(f"├── Columns: {list(data.columns)[:5]}{'...' if len(data.columns) > 5 else ''}")
                if 'max_precip' in data.columns:
                    print(f"└── Max precipitation events: {len(data)}")
                break
            elif len(data) > 0:
                print(f"\n📋 First non-empty dataset (station {i}): {len(data)} items")
                break

    print(f"\n✅ {name} summary complete!")
    return successful, empty


def create_gauge_data_matched_nodelay(Data_all, selected_stations, Radar_data_obj, temperature='Tair'):
    """
    Create gauge data matched with no delay (nodelay) for specified temperature variable.

    This function replicates the original code for creating Guage_data_macthed_Tair_nodelay
    and Guage_data_macthed_Tdew_nodelay variables from Scalling_new.ipynb.

    Parameters:
    -----------
    Data_all : list
        List of dataframes containing all station data
    selected_stations : list/array
        List of selected station indices
    Radar_data_obj : list
        List of radar data objects (one per season)
    temperature : str
        Temperature variable name ('Tair' or 'Tdew')

    Returns:
    --------
    list
        List containing data for each season (4 seasons)
    """
    import datetime
    import warnings
    warnings.filterwarnings("ignore")

    print(f"🔄 Creating gauge data matched nodelay for {temperature}...")

    Guage_data_matched_nodelay = list()

    for s in range(4):  # 4 seasons
        print(f"📅 Processing season {s+1}/4...")
        Guage_data_matched_temp = list()

        for st in selected_stations:
            print(f"  🏁 Station {st}")
            Data = Data_all[st].copy()
            Data = Data[Data[temperature].notna()]

            if len(Data) > 0:
                change_res_index = np.where(Data.index >= datetime.datetime(2012, 12, 10, 0, 6))[0][0]

                Data_resampled_before = Data[temperature].iloc[:change_res_index].resample('10min').mean()
                Data_resampled_after = Data[temperature].iloc[change_res_index:].resample('6min').mean()
                Data_resampled_before_count = Data[temperature].iloc[:change_res_index].resample('10min').count() / 10
                Data_resampled_after_count = Data[temperature].iloc[change_res_index:].resample('6min').count() / 6

                Data_resampled_before = Data_resampled_before[Data_resampled_before.notna()]
                Data_resampled_after = Data_resampled_after[Data_resampled_after.notna()]
                Data_resampled = pd.concat([Data_resampled_before, Data_resampled_after])

                Data_resampled = Data_resampled[Data_resampled.index.isin(pd.DatetimeIndex(Radar_data_obj[s].index))]

                Guage_data_matched_temp.append(Data_resampled.copy())
            else:
                Guage_data_matched_temp.append(list())

        Guage_data_matched_nodelay.append(Guage_data_matched_temp)

    print(f"✅ Created gauge data matched nodelay for {temperature}: {len(Guage_data_matched_nodelay)} seasons")
    return Guage_data_matched_nodelay


def create_guage_data_matched_tair_nodelay(Data_all, selected_stations, Radar_data_obj):
    """
    Create Guage_data_macthed_Tair_nodelay variable exactly as in Scalling_new.ipynb.

    Parameters:
    -----------
    Data_all : list
        List of dataframes containing all station data
    selected_stations : list/array
        List of selected station indices
    Radar_data_obj : list
        List of radar data objects (one per season)

    Returns:
    --------
    list
        Guage_data_macthed_Tair_nodelay variable
    """
    print("🎯 Creating Guage_data_macthed_Tair_nodelay...")

    Guage_data_macthed_Tair_nodelay = create_gauge_data_matched_nodelay(
        Data_all, selected_stations, Radar_data_obj, temperature='Tair'
    )

    print("✅ Guage_data_macthed_Tair_nodelay created successfully!")
    return Guage_data_macthed_Tair_nodelay


def create_guage_data_matched_tdew_nodelay(Data_all, selected_stations, Radar_data_obj):
    """
    Create Guage_data_macthed_Tdew_nodelay variable exactly as in Scalling_new.ipynb.

    Parameters:
    -----------
    Data_all : list
        List of dataframes containing all station data
    selected_stations : list/array
        List of selected station indices
    Radar_data_obj : list
        List of radar data objects (one per season)

    Returns:
    --------
    list
        Guage_data_macthed_Tdew_nodelay variable
    """
    print("🎯 Creating Guage_data_macthed_Tdew_nodelay...")

    Guage_data_macthed_Tdew_nodelay = create_gauge_data_matched_nodelay(
        Data_all, selected_stations, Radar_data_obj, temperature='Tdew'
    )

    print("✅ Guage_data_macthed_Tdew_nodelay created successfully!")
    return Guage_data_macthed_Tdew_nodelay


def create_gauge_data_matched_3hr(Guage_data_matched_nodelay, selected_stations, variable_name):
    """
    Create gauge data matched with 3-hour delay from nodelay data.

    This function replicates the original code for creating Guage_data_macthed_Tair_3hr
    and Guage_data_macthed_Tdew_3hr variables from Scalling_new.ipynb.

    Parameters:
    -----------
    Guage_data_matched_nodelay : list
        Output from create_gauge_data_matched_nodelay function
    selected_stations : list/array
        List of selected station indices
    variable_name : str
        Name of the variable being processed (for logging)

    Returns:
    --------
    list
        List containing 3-hour delayed data for each season
    """
    from datetime import timedelta

    print(f"🔄 Creating gauge data matched 3hr for {variable_name}...")

    Guage_data_matched_3hr = list()

    for s in range(4):  # 4 seasons
        print(f"📅 Processing season {s+1}/4...")
        Guage_data_matched_3hr_before_temp = list()

        for st in range(len(selected_stations)):
            data = pd.DataFrame()

            if len(Guage_data_matched_nodelay[s][st]) > 0:
                data['datetime'] = Guage_data_matched_nodelay[s][st].index + timedelta(hours=3)
                data['Temp'] = np.asarray(Guage_data_matched_nodelay[s][st])
                data = data.set_index('datetime')
                Guage_data_matched_3hr_before_temp.append(data)
            else:
                Guage_data_matched_3hr_before_temp.append(list())

        Guage_data_matched_3hr.append(Guage_data_matched_3hr_before_temp)

    print(f"✅ Created gauge data matched 3hr for {variable_name}: {len(Guage_data_matched_3hr)} seasons")
    return Guage_data_matched_3hr


def create_guage_data_matched_tair_3hr(Guage_data_matched_Tair_nodelay, selected_stations):
    """
    Create Guage_data_macthed_Tair_3hr variable exactly as in Scalling_new.ipynb.

    Parameters:
    -----------
    Guage_data_matched_Tair_nodelay : list
        Pre-computed nodelay data for Tair
    selected_stations : list/array
        List of selected station indices

    Returns:
    --------
    list
        Guage_data_macthed_Tair_3hr variable
    """
    print("🎯 Creating Guage_data_macthed_Tair_3hr from nodelay data...")

    Guage_data_macthed_Tair_3hr = create_gauge_data_matched_3hr(
        Guage_data_matched_Tair_nodelay, selected_stations, 'Tair'
    )

    print("✅ Guage_data_macthed_Tair_3hr created successfully!")
    return Guage_data_macthed_Tair_3hr


def create_guage_data_matched_tdew_3hr(Guage_data_matched_Tdew_nodelay, selected_stations):
    """
    Create Guage_data_macthed_Tdew_3hr variable exactly as in Scalling_new.ipynb.

    Parameters:
    -----------
    Guage_data_matched_Tdew_nodelay : list
        Pre-computed nodelay data for Tdew
    selected_stations : list/array
        List of selected station indices

    Returns:
    --------
    list
        Guage_data_macthed_Tdew_3hr variable
    """
    print("🎯 Creating Guage_data_macthed_Tdew_3hr from nodelay data...")

    Guage_data_macthed_Tdew_3hr = create_gauge_data_matched_3hr(
        Guage_data_matched_Tdew_nodelay, selected_stations, 'Tdew'
    )

    print("✅ Guage_data_macthed_Tdew_3hr created successfully!")
    return Guage_data_macthed_Tdew_3hr


def _seasonal_frames(folder, prefix):
    return [
        pd.read_feather(INPUTS / folder / f'{prefix}_{season}.ftr').set_index('datetime')
        for season in range(4)
    ]


def load_radar_data_obj():
    """Snapshot radar objects used for the object-based replication."""
    return _seasonal_frames('SydneyRadar/Thunderstorm_properties1_ftr', 'Radar_data_obj')


def load_connected_objs():
    """Read the identifiers of storms touching the radar boundary."""
    objects = []
    for number in CONNECTED_FILE_ORDER:
        with Dataset(INPUTS / 'connected_obj' / f'{number}.nc', 'r') as file:
            objects.append(file.variables['Area'][:].data)
    return objects


def load_radar_data_obj_hr_all_06mmhr():
    return _seasonal_frames('hourly_06', 'Radar_data_obj_hr_all_06mmhr')


def load_radar_data_obj_hr_all_01mmhr():
    return _seasonal_frames('hourly_01', 'Radar_data_obj_hr_01mmhr')


def create_guage_data_matched_tdew_nodelay_all_hr_06mmhr(Data_all, selected_stations, Radar_data_obj_hr_all_06mmhr):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr
    """
    import pandas as pd

    print("🎯 Creating Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr...")

    temperature = 'Tdew'
    Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr = list()
    df = Radar_data_obj_hr_all_06mmhr

    for s in range(4):
        Guage_data_macthed_temp = list()
        for st in selected_stations:
            print(st)
            Data = Data_all[st].copy()
            Data = Data[Data[temperature].notna()]
            if len(Data) > 0:
                Data_resampled = Data[temperature].resample('60min').mean()
                Data_resampled = Data_resampled[Data_resampled.index.isin(pd.DatetimeIndex(df[s].index))]
                Guage_data_macthed_temp.append(Data_resampled.copy())
            else:
                Guage_data_macthed_temp.append(list())
        Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr.append(Guage_data_macthed_temp)

    print("✅ Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr created successfully!")
    return Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr


def create_guage_data_matched_tair_nodelay_all_hr_06mmhr(Data_all, selected_stations, Radar_data_obj_hr_all_06mmhr):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tair_nodelay_all_hr_06mmhr
    """
    import pandas as pd

    print("🎯 Creating Guage_data_macthed_Tair_nodelay_all_hr_06mmhr...")

    temperature = 'Tair'
    Guage_data_macthed_Tair_nodelay_all_hr_06mmhr = list()
    df = Radar_data_obj_hr_all_06mmhr

    for s in range(4):
        Guage_data_macthed_temp = list()
        for st in selected_stations:
            print(st)
            Data = Data_all[st].copy()
            Data = Data[Data[temperature].notna()]
            if len(Data) > 0:
                Data_resampled = Data[temperature].resample('60min').mean()
                Data_resampled = Data_resampled[Data_resampled.index.isin(pd.DatetimeIndex(df[s].index))]
                Guage_data_macthed_temp.append(Data_resampled.copy())
            else:
                Guage_data_macthed_temp.append(list())
        Guage_data_macthed_Tair_nodelay_all_hr_06mmhr.append(Guage_data_macthed_temp)

    print("✅ Guage_data_macthed_Tair_nodelay_all_hr_06mmhr created successfully!")
    return Guage_data_macthed_Tair_nodelay_all_hr_06mmhr


def create_guage_data_matched_tdew_nodelay_all_hr_01mmhr(Data_all, selected_stations, Radar_data_obj_hr_all_01mmhr):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr
    """
    import pandas as pd

    print("🎯 Creating Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr...")

    temperature = 'Tdew'
    Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr = list()
    df = Radar_data_obj_hr_all_01mmhr

    for s in range(4):
        Guage_data_macthed_temp = list()
        for st in selected_stations:
            print(st)
            Data = Data_all[st].copy()
            Data = Data[Data[temperature].notna()]
            if len(Data) > 0:
                Data_resampled = Data[temperature].resample('60min').mean()
                Data_resampled = Data_resampled[Data_resampled.index.isin(pd.DatetimeIndex(df[s].index))]
                Guage_data_macthed_temp.append(Data_resampled.copy())
            else:
                Guage_data_macthed_temp.append(list())
        Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr.append(Guage_data_macthed_temp)

    print("✅ Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr created successfully!")
    return Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr


def create_guage_data_matched_tair_nodelay_all_hr_01mmhr(Data_all, selected_stations, Radar_data_obj_hr_all_01mmhr):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tair_nodelay_all_hr_01mmhr
    """
    import pandas as pd

    print("🎯 Creating Guage_data_macthed_Tair_nodelay_all_hr_01mmhr...")

    temperature = 'Tair'
    Guage_data_macthed_Tair_nodelay_all_hr_01mmhr = list()
    df = Radar_data_obj_hr_all_01mmhr

    for s in range(4):
        Guage_data_macthed_temp = list()
        for st in selected_stations:
            print(st)
            Data = Data_all[st].copy()
            Data = Data[Data[temperature].notna()]
            if len(Data) > 0:
                Data_resampled = Data[temperature].resample('60min').mean()
                Data_resampled = Data_resampled[Data_resampled.index.isin(pd.DatetimeIndex(df[s].index))]
                Guage_data_macthed_temp.append(Data_resampled.copy())
            else:
                Guage_data_macthed_temp.append(list())
        Guage_data_macthed_Tair_nodelay_all_hr_01mmhr.append(Guage_data_macthed_temp)

    print("✅ Guage_data_macthed_Tair_nodelay_all_hr_01mmhr created successfully!")
    return Guage_data_macthed_Tair_nodelay_all_hr_01mmhr


def create_guage_data_matched_tdew_nhr_all_hr_06mmhr(Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr, selected_stations):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tdew_nhr_all_hr_06mmhr
    """
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    print("🎯 Creating Guage_data_macthed_Tdew_nhr_all_hr_06mmhr...")

    Guage_data_macthed_Tdew_nhr_all_hr_06mmhr = list()

    for s in range(4):
        Guage_data_macthed_nhr_before_temp = list()
        for st in range(len(selected_stations)):
            data_with_delays = pd.DataFrame()
            data_with_delays['datetime'] = Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr[s][st].index
            data_with_delays['Temp'] = np.asarray(Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr[s][st])
            data_with_delays = data_with_delays.set_index('datetime')
            if len(Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr[s][st]) > 0:
                for delay in range(-24, 25, 1):
                    data = pd.DataFrame()
                    data['datetime'] = Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr[s][st].index + timedelta(hours=delay)
                    data['Temp'] = np.asarray(Guage_data_macthed_Tdew_nodelay_all_hr_06mmhr[s][st])
                    data = data.set_index('datetime')
                    data_with_delays['Temp ' + str(-1 * delay) + "hr"] = data['Temp']
                data_with_delays = data_with_delays.drop('Temp', axis=1)
                Guage_data_macthed_nhr_before_temp.append(data_with_delays)
            else:
                Guage_data_macthed_nhr_before_temp.append(list())
        Guage_data_macthed_Tdew_nhr_all_hr_06mmhr.append(Guage_data_macthed_nhr_before_temp)

    print("✅ Guage_data_macthed_Tdew_nhr_all_hr_06mmhr created successfully!")
    return Guage_data_macthed_Tdew_nhr_all_hr_06mmhr


def create_guage_data_matched_tair_nhr_all_hr_06mmhr(Guage_data_macthed_Tair_nodelay_all_hr_06mmhr, selected_stations):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tair_nhr_all_hr_06mmhr
    """
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    print("🎯 Creating Guage_data_macthed_Tair_nhr_all_hr_06mmhr...")

    Guage_data_macthed_Tair_nhr_all_hr_06mmhr = list()

    for s in range(4):
        Guage_data_macthed_nhr_before_temp = list()
        for st in range(len(selected_stations)):
            data_with_delays = pd.DataFrame()
            data_with_delays['datetime'] = Guage_data_macthed_Tair_nodelay_all_hr_06mmhr[s][st].index
            data_with_delays['Temp'] = np.asarray(Guage_data_macthed_Tair_nodelay_all_hr_06mmhr[s][st])
            data_with_delays = data_with_delays.set_index('datetime')
            if len(Guage_data_macthed_Tair_nodelay_all_hr_06mmhr[s][st]) > 0:
                for delay in range(-24, 25, 1):
                    data = pd.DataFrame()
                    data['datetime'] = Guage_data_macthed_Tair_nodelay_all_hr_06mmhr[s][st].index + timedelta(hours=delay)
                    data['Temp'] = np.asarray(Guage_data_macthed_Tair_nodelay_all_hr_06mmhr[s][st])
                    data = data.set_index('datetime')
                    data_with_delays['Temp ' + str(-1 * delay) + "hr"] = data['Temp']
                data_with_delays = data_with_delays.drop('Temp', axis=1)
                Guage_data_macthed_nhr_before_temp.append(data_with_delays)
            else:
                Guage_data_macthed_nhr_before_temp.append(list())
        Guage_data_macthed_Tair_nhr_all_hr_06mmhr.append(Guage_data_macthed_nhr_before_temp)

    print("✅ Guage_data_macthed_Tair_nhr_all_hr_06mmhr created successfully!")
    return Guage_data_macthed_Tair_nhr_all_hr_06mmhr


def create_guage_data_matched_tdew_nhr_all_hr_01mmhr(Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr, selected_stations):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tdew_nhr_all_hr_01mmhr
    """
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    print("🎯 Creating Guage_data_macthed_Tdew_nhr_all_hr_01mmhr...")

    Guage_data_macthed_Tdew_nhr_all_hr_01mmhr = list()

    for s in range(4):
        Guage_data_macthed_nhr_before_temp = list()
        for st in range(len(selected_stations)):
            data_with_delays = pd.DataFrame()
            data_with_delays['datetime'] = Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr[s][st].index
            data_with_delays['Temp'] = np.asarray(Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr[s][st])
            data_with_delays = data_with_delays.set_index('datetime')
            if len(Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr[s][st]) > 0:
                for delay in range(-24, 25, 1):
                    data = pd.DataFrame()
                    data['datetime'] = Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr[s][st].index + timedelta(hours=delay)
                    data['Temp'] = np.asarray(Guage_data_macthed_Tdew_nodelay_all_hr_01mmhr[s][st])
                    data = data.set_index('datetime')
                    data_with_delays['Temp ' + str(-1 * delay) + "hr"] = data['Temp']
                data_with_delays = data_with_delays.drop('Temp', axis=1)
                Guage_data_macthed_nhr_before_temp.append(data_with_delays)
            else:
                Guage_data_macthed_nhr_before_temp.append(list())
        Guage_data_macthed_Tdew_nhr_all_hr_01mmhr.append(Guage_data_macthed_nhr_before_temp)

    print("✅ Guage_data_macthed_Tdew_nhr_all_hr_01mmhr created successfully!")
    return Guage_data_macthed_Tdew_nhr_all_hr_01mmhr


def create_guage_data_matched_tair_nhr_all_hr_01mmhr(Guage_data_macthed_Tair_nodelay_all_hr_01mmhr, selected_stations):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tair_nhr_all_hr_01mmhr
    """
    import pandas as pd
    import numpy as np
    from datetime import timedelta

    print("🎯 Creating Guage_data_macthed_Tair_nhr_all_hr_01mmhr...")

    Guage_data_macthed_Tair_nhr_all_hr_01mmhr = list()

    for s in range(4):
        Guage_data_macthed_nhr_before_temp = list()
        for st in range(len(selected_stations)):
            data_with_delays = pd.DataFrame()
            data_with_delays['datetime'] = Guage_data_macthed_Tair_nodelay_all_hr_01mmhr[s][st].index
            data_with_delays['Temp'] = np.asarray(Guage_data_macthed_Tair_nodelay_all_hr_01mmhr[s][st])
            data_with_delays = data_with_delays.set_index('datetime')
            if len(Guage_data_macthed_Tair_nodelay_all_hr_01mmhr[s][st]) > 0:
                for delay in range(-24, 25, 1):
                    data = pd.DataFrame()
                    data['datetime'] = Guage_data_macthed_Tair_nodelay_all_hr_01mmhr[s][st].index + timedelta(hours=delay)
                    data['Temp'] = np.asarray(Guage_data_macthed_Tair_nodelay_all_hr_01mmhr[s][st])
                    data = data.set_index('datetime')
                    data_with_delays['Temp ' + str(-1 * delay) + "hr"] = data['Temp']
                data_with_delays = data_with_delays.drop('Temp', axis=1)
                Guage_data_macthed_nhr_before_temp.append(data_with_delays)
            else:
                Guage_data_macthed_nhr_before_temp.append(list())
        Guage_data_macthed_Tair_nhr_all_hr_01mmhr.append(Guage_data_macthed_nhr_before_temp)

    print("✅ Guage_data_macthed_Tair_nhr_all_hr_01mmhr created successfully!")
    return Guage_data_macthed_Tair_nhr_all_hr_01mmhr


def create_guage_data_matched_tdew24hrave_nhr_all_hr_06mmhr(Guage_data_macthed_Tdew_nhr_all_hr_06mmhr):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tdew24hrave_nhr_all_hr_06mmhr
    """
    import pandas as pd
    import numpy as np

    print("🎯 Creating Guage_data_macthed_Tdew24hrave_nhr_all_hr_06mmhr...")

    Guage_data_macthed_Tdew24hrave_nhr_all_hr_06mmhr = list()
    t_span = 12

    for s in range(4):
        print(s)
        Guage_data_macthed_Tdew24hrave_nhr_all_hr_06mmhr_temp = list()
        for st in range(len(Guage_data_macthed_Tdew_nhr_all_hr_06mmhr[s])):
            temp_df = pd.DataFrame()
            if len(Guage_data_macthed_Tdew_nhr_all_hr_06mmhr[s][st]) > 0:
                temp_delay = np.asarray(Guage_data_macthed_Tdew_nhr_all_hr_06mmhr[s][st].keys())
                for delay in range(len(temp_delay)):
                    pairs = pd.DataFrame()
                    pairs['temp_moment'] = Guage_data_macthed_Tdew_nhr_all_hr_06mmhr[s][st][temp_delay[delay]].copy()
                    df = pairs['temp_moment'].copy()
                    pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
                    pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
                    pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']
                    temp_df[temp_delay[delay]] = pairs['temp'].copy()
                Guage_data_macthed_Tdew24hrave_nhr_all_hr_06mmhr_temp.append(temp_df)
            else:
                Guage_data_macthed_Tdew24hrave_nhr_all_hr_06mmhr_temp.append([])
        Guage_data_macthed_Tdew24hrave_nhr_all_hr_06mmhr.append(Guage_data_macthed_Tdew24hrave_nhr_all_hr_06mmhr_temp)

    print("✅ Guage_data_macthed_Tdew24hrave_nhr_all_hr_06mmhr created successfully!")
    return Guage_data_macthed_Tdew24hrave_nhr_all_hr_06mmhr


def create_guage_data_matched_tair24hrave_nhr_all_hr_06mmhr(Guage_data_macthed_Tair_nhr_all_hr_06mmhr):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tair24hrave_nhr_all_hr_06mmhr
    """
    import pandas as pd
    import numpy as np

    print("🎯 Creating Guage_data_macthed_Tair24hrave_nhr_all_hr_06mmhr...")

    Guage_data_macthed_Tair24hrave_nhr_all_hr_06mmhr = list()
    t_span = 12

    for s in range(4):
        print(s)
        Guage_data_macthed_Tair24hrave_nhr_all_hr_06mmhr_temp = list()
        for st in range(len(Guage_data_macthed_Tair_nhr_all_hr_06mmhr[s])):
            temp_df = pd.DataFrame()
            if len(Guage_data_macthed_Tair_nhr_all_hr_06mmhr[s][st]) > 0:
                temp_delay = np.asarray(Guage_data_macthed_Tair_nhr_all_hr_06mmhr[s][st].keys())
                for delay in range(len(temp_delay)):
                    pairs = pd.DataFrame()
                    pairs['temp_moment'] = Guage_data_macthed_Tair_nhr_all_hr_06mmhr[s][st][temp_delay[delay]].copy()
                    df = pairs['temp_moment'].copy()
                    pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
                    pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
                    pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']
                    temp_df[temp_delay[delay]] = pairs['temp'].copy()
                Guage_data_macthed_Tair24hrave_nhr_all_hr_06mmhr_temp.append(temp_df)
            else:
                Guage_data_macthed_Tair24hrave_nhr_all_hr_06mmhr_temp.append([])
        Guage_data_macthed_Tair24hrave_nhr_all_hr_06mmhr.append(Guage_data_macthed_Tair24hrave_nhr_all_hr_06mmhr_temp)

    print("✅ Guage_data_macthed_Tair24hrave_nhr_all_hr_06mmhr created successfully!")
    return Guage_data_macthed_Tair24hrave_nhr_all_hr_06mmhr


def create_guage_data_matched_tdew24hrave_nhr_all_hr_01mmhr(Guage_data_macthed_Tdew_nhr_all_hr_01mmhr):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tdew24hrave_nhr_all_hr_01mmhr
    """
    import pandas as pd
    import numpy as np

    print("🎯 Creating Guage_data_macthed_Tdew24hrave_nhr_all_hr_01mmhr...")

    Guage_data_macthed_Tdew24hrave_nhr_all_hr_01mmhr = list()
    t_span = 12

    for s in range(4):
        print(s)
        Guage_data_macthed_Tdew24hrave_nhr_all_hr_01mmhr_temp = list()
        for st in range(len(Guage_data_macthed_Tdew_nhr_all_hr_01mmhr[s])):
            temp_df = pd.DataFrame()
            if len(Guage_data_macthed_Tdew_nhr_all_hr_01mmhr[s][st]) > 0:
                temp_delay = np.asarray(Guage_data_macthed_Tdew_nhr_all_hr_01mmhr[s][st].keys())
                for delay in range(len(temp_delay)):
                    pairs = pd.DataFrame()
                    pairs['temp_moment'] = Guage_data_macthed_Tdew_nhr_all_hr_01mmhr[s][st][temp_delay[delay]].copy()
                    df = pairs['temp_moment'].copy()
                    pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
                    pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
                    pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']
                    temp_df[temp_delay[delay]] = pairs['temp'].copy()
                Guage_data_macthed_Tdew24hrave_nhr_all_hr_01mmhr_temp.append(temp_df)
            else:
                Guage_data_macthed_Tdew24hrave_nhr_all_hr_01mmhr_temp.append([])
        Guage_data_macthed_Tdew24hrave_nhr_all_hr_01mmhr.append(Guage_data_macthed_Tdew24hrave_nhr_all_hr_01mmhr_temp)

    print("✅ Guage_data_macthed_Tdew24hrave_nhr_all_hr_01mmhr created successfully!")
    return Guage_data_macthed_Tdew24hrave_nhr_all_hr_01mmhr


def create_guage_data_matched_tair24hrave_nhr_all_hr_01mmhr(Guage_data_macthed_Tair_nhr_all_hr_01mmhr):
    """
    Exact copy from Scalling_new.ipynb - Guage_data_macthed_Tair24hrave_nhr_all_hr_01mmhr
    """
    import pandas as pd
    import numpy as np

    print("🎯 Creating Guage_data_macthed_Tair24hrave_nhr_all_hr_01mmhr...")

    Guage_data_macthed_Tair24hrave_nhr_all_hr_01mmhr = list()
    t_span = 12

    for s in range(4):
        print(s)
        Guage_data_macthed_Tair24hrave_nhr_all_hr_01mmhr_temp = list()
        for st in range(len(Guage_data_macthed_Tair_nhr_all_hr_01mmhr[s])):
            temp_df = pd.DataFrame()
            if len(Guage_data_macthed_Tair_nhr_all_hr_01mmhr[s][st]) > 0:
                temp_delay = np.asarray(Guage_data_macthed_Tair_nhr_all_hr_01mmhr[s][st].keys())
                for delay in range(len(temp_delay)):
                    pairs = pd.DataFrame()
                    pairs['temp_moment'] = Guage_data_macthed_Tair_nhr_all_hr_01mmhr[s][st][temp_delay[delay]].copy()
                    df = pairs['temp_moment'].copy()
                    pairs['temp_moment_sum'] = df.rolling(str(t_span) + 'h', min_periods=1).sum() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).sum().iloc[::-1]
                    pairs['temp_moment_count'] = df.rolling(str(t_span) + 'h', min_periods=1).count() + df.iloc[::-1].rolling(str(t_span) + 'h', min_periods=1).count().iloc[::-1]
                    pairs['temp'] = pairs['temp_moment_sum'] / pairs['temp_moment_count']
                    temp_df[temp_delay[delay]] = pairs['temp'].copy()
                Guage_data_macthed_Tair24hrave_nhr_all_hr_01mmhr_temp.append(temp_df)
            else:
                Guage_data_macthed_Tair24hrave_nhr_all_hr_01mmhr_temp.append([])
        Guage_data_macthed_Tair24hrave_nhr_all_hr_01mmhr.append(Guage_data_macthed_Tair24hrave_nhr_all_hr_01mmhr_temp)

    print("✅ Guage_data_macthed_Tair24hrave_nhr_all_hr_01mmhr created successfully!")
    return Guage_data_macthed_Tair24hrave_nhr_all_hr_01mmhr


def create_radar_3d_matched_06mmhr_tair(Radar_data_obj_hr_all_06mmhr, Guage_data_macthed, selected_stations, xloc_list, yloc_list):
    """
    Create Radar_data_obj_3d_matched_hr_all_06mmhr_Tair exactly as in Scalling_new.ipynb
    Exact copy of lines 9877-9950 from Scalling_new.ipynb
    """
    import pandas as pd
    import numpy as np

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    Radar_data_obj_3d_matched_hr_all_06mmhr_Tair=list()
    for s in range(4):
        print(s)
        D_array_name=list()
        T_array_name=list()
        for st in range(len(selected_stations)):
            D_array_name.append('D'+str(st))
            T_array_name.append('T'+str(st))
        Radar_data_st_matched_temp=pd.DataFrame()
        #### for just removing touching objects
        df=Radar_data_obj_hr_all_06mmhr[s].copy()
        #### for removing touching storms
        # df=Radar_data_obj[s][Radar_data_obj[s]['label'].isin(connected_objs[s])]

        for st in range(len(selected_stations)):
              df['D'+str(st)]=calc_distance(np.asarray(df.Centroid_X),np.asarray(df.Centroid_Y),xloc_list[st],yloc_list[st])
              if len(Guage_data_macthed[s][st])>0:
                  df['T'+str(st)]=Guage_data_macthed[s][st]
              else:
                  df['T'+str(st)]=np.nan


        ######
        df0=df.groupby(["label"]).count()
        ####### for hourly objects you may not need to have objects lasting more than 3 timesteps
        df1=df0[df0.area>=1]
        df=df[df.label.isin(df1.index)]
        ######

        df['indx']=np.arange(len(df))
        df['DateTime']=df.index
        df=df.set_index('indx')


        df_selected=df.loc[df.groupby(["label"])["Ismax"].idxmax()]
        df_selected=df_selected.set_index('DateTime')

        T_df=df_selected[T_array_name].copy()
        D_df=df_selected[D_array_name].copy()
        for st in range(len(selected_stations)):
            T_df=T_df.rename(columns={'T'+str(st): 'D'+str(st)})
        D_df[D_df.notna()]=1
        T_df[T_df.notna()]=1
        mask=D_df*T_df

        D_mask=df_selected[D_array_name].copy()
        T_mask=df_selected[T_array_name].copy()

        D_mask['d_match']=(mask*D_mask).min(axis=1)
        data=D_mask['d_match'].copy()
        for c in D_array_name:
            D_mask[c]=D_mask[c].where(D_mask[c]==D_mask['d_match'])  # keep the nearest station only

        # The paper renamed D1..D29, so station 0 never supplied t_match.
        for st in range(STATION_0_OFFSET, len(selected_stations) + STATION_0_OFFSET):
            D_mask=D_mask.rename(columns={'D'+str(st): 'T'+str(st)})
        D_mask[D_mask.notna()]=1
        T_mask=df_selected[T_array_name].copy()
        data=pd.concat([data,(D_mask*T_mask).max(axis=1)],axis=1)
        data=data.rename(columns={0:'t_match'})

        df_selected=pd.concat([df_selected,data],axis=1)
        Radar_data_obj_3d_matched_hr_all_06mmhr_Tair.append(df_selected)

    return Radar_data_obj_3d_matched_hr_all_06mmhr_Tair


def create_radar_3d_matched_01mmhr_tair(Radar_data_obj_hr_all_01mmhr, Guage_data_macthed, selected_stations, xloc_list, yloc_list):
    """
    Create Radar_data_obj_3d_matched_hr_all_01mmhr_Tair exactly as in Scalling_new.ipynb
    Exact copy of lines 9980-10050 from Scalling_new.ipynb
    """
    import pandas as pd
    import numpy as np

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    Radar_data_obj_3d_matched_hr_all_01mmhr_Tair=list()
    for s in range(4):
        print(s)
        D_array_name=list()
        T_array_name=list()
        for st in range(len(selected_stations)):
            D_array_name.append('D'+str(st))
            T_array_name.append('T'+str(st))
        Radar_data_st_matched_temp=pd.DataFrame()
        #### for just removing touching objects
        df=Radar_data_obj_hr_all_01mmhr[s].copy()
        #### for removing touching storms
        # df=Radar_data_obj[s][Radar_data_obj[s]['label'].isin(connected_objs[s])]

        for st in range(len(selected_stations)):
              df['D'+str(st)]=calc_distance(np.asarray(df.Centroid_X),np.asarray(df.Centroid_Y),xloc_list[st],yloc_list[st])
              if len(Guage_data_macthed[s][st])>0:
                  df['T'+str(st)]=Guage_data_macthed[s][st]
              else:
                  df['T'+str(st)]=np.nan


        ######
        df0=df.groupby(["label"]).count()
        ####### for hourly objects you may not need to have objects lasting more than 3 timesteps
        df1=df0[df0.area>=1]
        df=df[df.label.isin(df1.index)]
        ######

        df['indx']=np.arange(len(df))
        df['DateTime']=df.index
        df=df.set_index('indx')


        df_selected=df.loc[df.groupby(["label"])["Ismax"].idxmax()]
        df_selected=df_selected.set_index('DateTime')

        T_df=df_selected[T_array_name].copy()
        D_df=df_selected[D_array_name].copy()
        for st in range(len(selected_stations)):
            T_df=T_df.rename(columns={'T'+str(st): 'D'+str(st)})
        D_df[D_df.notna()]=1
        T_df[T_df.notna()]=1
        mask=D_df*T_df

        D_mask=df_selected[D_array_name].copy()
        T_mask=df_selected[T_array_name].copy()

        D_mask['d_match']=(mask*D_mask).min(axis=1)
        data=D_mask['d_match'].copy()
        for c in D_array_name:
            D_mask[c]=D_mask[c].where(D_mask[c]==D_mask['d_match'])  # keep the nearest station only

        # The paper renamed D1..D29, so station 0 never supplied t_match.
        for st in range(STATION_0_OFFSET, len(selected_stations) + STATION_0_OFFSET):
            D_mask=D_mask.rename(columns={'D'+str(st): 'T'+str(st)})
        D_mask[D_mask.notna()]=1
        T_mask=df_selected[T_array_name].copy()
        data=pd.concat([data,(D_mask*T_mask).max(axis=1)],axis=1)
        data=data.rename(columns={0:'t_match'})

        df_selected=pd.concat([df_selected,data],axis=1)
        Radar_data_obj_3d_matched_hr_all_01mmhr_Tair.append(df_selected)

    return Radar_data_obj_3d_matched_hr_all_01mmhr_Tair


def create_radar_3d_matched_06mmhr_tdew(Radar_data_obj_hr_all_06mmhr, Guage_data_macthed, selected_stations, xloc_list, yloc_list):
    """
    Create Radar_data_obj_3d_matched_hr_all_06mmhr_Tdew exactly as in Scalling_new.ipynb
    Exact copy of lines 10110-10180 from Scalling_new.ipynb
    """
    import pandas as pd
    import numpy as np

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    Radar_data_obj_3d_matched_hr_all_06mmhr_Tdew=list()
    for s in range(4):
        print(s)
        D_array_name=list()
        T_array_name=list()
        for st in range(len(selected_stations)):
            D_array_name.append('D'+str(st))
            T_array_name.append('T'+str(st))
        Radar_data_st_matched_temp=pd.DataFrame()
        #### for just removing touching objects
        df=Radar_data_obj_hr_all_06mmhr[s].copy()
        #### for removing touching storms
        # df=Radar_data_obj[s][Radar_data_obj[s]['label'].isin(connected_objs[s])]

        for st in range(len(selected_stations)):
              df['D'+str(st)]=calc_distance(np.asarray(df.Centroid_X),np.asarray(df.Centroid_Y),xloc_list[st],yloc_list[st])
              if len(Guage_data_macthed[s][st])>0:
                  df['T'+str(st)]=Guage_data_macthed[s][st]
              else:
                  df['T'+str(st)]=np.nan


        ######
        df0=df.groupby(["label"]).count()
        ####### for hourly objects you may not need to have objects lasting more than 3 timesteps
        df1=df0[df0.area>=1]
        df=df[df.label.isin(df1.index)]
        ######

        df['indx']=np.arange(len(df))
        df['DateTime']=df.index
        df=df.set_index('indx')


        df_selected=df.loc[df.groupby(["label"])["Ismax"].idxmax()]
        df_selected=df_selected.set_index('DateTime')

        T_df=df_selected[T_array_name].copy()
        D_df=df_selected[D_array_name].copy()
        for st in range(len(selected_stations)):
            T_df=T_df.rename(columns={'T'+str(st): 'D'+str(st)})
        D_df[D_df.notna()]=1
        T_df[T_df.notna()]=1
        mask=D_df*T_df

        D_mask=df_selected[D_array_name].copy()
        T_mask=df_selected[T_array_name].copy()

        D_mask['d_match']=(mask*D_mask).min(axis=1)
        data=D_mask['d_match'].copy()
        for c in D_array_name:
            D_mask[c]=D_mask[c].where(D_mask[c]==D_mask['d_match'])  # keep the nearest station only

        # The paper renamed D1..D29, so station 0 never supplied t_match.
        for st in range(STATION_0_OFFSET, len(selected_stations) + STATION_0_OFFSET):
            D_mask=D_mask.rename(columns={'D'+str(st): 'T'+str(st)})
        D_mask[D_mask.notna()]=1
        T_mask=df_selected[T_array_name].copy()
        data=pd.concat([data,(D_mask*T_mask).max(axis=1)],axis=1)
        data=data.rename(columns={0:'t_match'})

        df_selected=pd.concat([df_selected,data],axis=1)
        Radar_data_obj_3d_matched_hr_all_06mmhr_Tdew.append(df_selected)

    return Radar_data_obj_3d_matched_hr_all_06mmhr_Tdew


def create_radar_3d_matched_01mmhr_tdew(Radar_data_obj_hr_all_01mmhr, Guage_data_macthed, selected_stations, xloc_list, yloc_list):
    """
    Create Radar_data_obj_3d_matched_hr_all_01mmhr_Tdew exactly as in Scalling_new.ipynb
    Exact copy of lines 10210-10280 from Scalling_new.ipynb
    """
    import pandas as pd
    import numpy as np

    def calc_distance(X_array, Y_array, X, Y):
        return ((X_array - X)**2 + (Y_array - Y)**2)**0.5

    Radar_data_obj_3d_matched_hr_all_01mmhr_Tdew=list()
    for s in range(4):
        print(s)
        D_array_name=list()
        T_array_name=list()
        for st in range(len(selected_stations)):
            D_array_name.append('D'+str(st))
            T_array_name.append('T'+str(st))
        Radar_data_st_matched_temp=pd.DataFrame()
        #### for just removing touching objects
        df=Radar_data_obj_hr_all_01mmhr[s].copy()
        #### for removing touching storms
        # df=Radar_data_obj[s][Radar_data_obj[s]['label'].isin(connected_objs[s])]

        for st in range(len(selected_stations)):
              df['D'+str(st)]=calc_distance(np.asarray(df.Centroid_X),np.asarray(df.Centroid_Y),xloc_list[st],yloc_list[st])
              if len(Guage_data_macthed[s][st])>0:
                  df['T'+str(st)]=Guage_data_macthed[s][st]
              else:
                  df['T'+str(st)]=np.nan


        ######
        df0=df.groupby(["label"]).count()
        ####### for hourly objects you may not need to have objects lasting more than 3 timesteps
        df1=df0[df0.area>=1]
        df=df[df.label.isin(df1.index)]
        ######

        df['indx']=np.arange(len(df))
        df['DateTime']=df.index
        df=df.set_index('indx')


        df_selected=df.loc[df.groupby(["label"])["Ismax"].idxmax()]
        df_selected=df_selected.set_index('DateTime')

        T_df=df_selected[T_array_name].copy()
        D_df=df_selected[D_array_name].copy()
        for st in range(len(selected_stations)):
            T_df=T_df.rename(columns={'T'+str(st): 'D'+str(st)})
        D_df[D_df.notna()]=1
        T_df[T_df.notna()]=1
        mask=D_df*T_df

        D_mask=df_selected[D_array_name].copy()
        T_mask=df_selected[T_array_name].copy()

        D_mask['d_match']=(mask*D_mask).min(axis=1)
        data=D_mask['d_match'].copy()
        for c in D_array_name:
            D_mask[c]=D_mask[c].where(D_mask[c]==D_mask['d_match'])  # keep the nearest station only

        # The paper renamed D1..D29, so station 0 never supplied t_match.
        for st in range(STATION_0_OFFSET, len(selected_stations) + STATION_0_OFFSET):
            D_mask=D_mask.rename(columns={'D'+str(st): 'T'+str(st)})
        D_mask[D_mask.notna()]=1
        T_mask=df_selected[T_array_name].copy()
        data=pd.concat([data,(D_mask*T_mask).max(axis=1)],axis=1)
        data=data.rename(columns={0:'t_match'})

        df_selected=pd.concat([df_selected,data],axis=1)
        Radar_data_obj_3d_matched_hr_all_01mmhr_Tdew.append(df_selected)

    return Radar_data_obj_3d_matched_hr_all_01mmhr_Tdew

def find_rows_with_max_property(df, groupby, property):
    """Helper function for loch_wasko analysis - exact copy from original notebook"""
    dff = df.copy()
    dff = dff.reset_index()
    max_index = dff.groupby(groupby)[property].idxmax()
    return dff.loc[max_index]

def create_loch_wasko_lists(Radar_data_matched_list, pairs_list, rad_all=None):
    """
    Create loch_list, wasko_list, and loch_wasko_list.

    This function creates:
    - loch_list: Concatenated Lochbihler data across all seasons (or uses provided rad_all)
    - wasko_list: Integrated wasko data across all stations
    - loch_wasko_list: Matched events between radar objects and gauge stations

    Parameters:
    -----------
    Radar_data_matched_list : list or None
        List of radar data objects (e.g., [Radar_data_obj_3d_matched_hr_all_06mmhr_Tdew, Radar_data_obj_3d_matched_hr_all_06mmhr_Tair])
        Can be None if rad_all is provided.
    pairs_list : list
        List of pairs data (e.g., [pairs_list_radar_Tdew_masked, pairs_list_radar_Tair_masked])
    rad_all : list, optional
        Pre-created rad_all list [rad_all_Tdew, rad_all_Tair] with all variables.
        If provided, will use this instead of creating loch_list from Radar_data_matched_list.
        This is the FAST path - skips concatenation and D/T column dropping.

    Returns:
    --------
    tuple
        (loch_list, wasko_list, wasko_list_unique_date, loch_wasko_list, rad_all)
        - If rad_all was provided, returns it back along with other lists
        - If rad_all was None, creates it from Radar_data_matched_list
    """
    import pandas as pd
    import numpy as np

    # Check if we should use pre-created rad_all or create loch_list from scratch
    if rad_all is not None:
        print("⚡ Using pre-created rad_all (FAST path - skipping concatenation and D/T dropping)...")
        loch_list = rad_all  # rad_all IS loch_list with all variables included!
        print(f"   ✅ rad_all[0] (Tdew): {len(rad_all[0]):,} records")
        print(f"   ✅ rad_all[1] (Tair): {len(rad_all[1]):,} records")
    else:
        print("🔄 Creating loch_list from Radar_data_matched_list (SLOW path)...")

        # Original logic - create loch_list from scratch
        loch_list = list()

        for c in range(len(Radar_data_matched_list)):
            print(f"Processing dataset {c}/{len(Radar_data_matched_list)}")
            Radar_data_matched = Radar_data_matched_list[c]
            Lochbihler = pd.DataFrame()

            ### this is for concating all the seasons. Note that the Radar_data_obj_3d_matched_... consists of 4 members for each season
            for s in range(len(Radar_data_matched)):
                Lochbihler = pd.concat([Lochbihler, Radar_data_matched[s].reset_index()])

            Lochbihler = Lochbihler.drop(['D0', 'T0', 'D1', 'T1', 'D2', 'T2', 'D3', 'T3',
                   'D4', 'T4', 'D5', 'T5', 'D6', 'T6', 'D7', 'T7', 'D8', 'T8', 'D9', 'T9',
                   'D10', 'T10', 'D11', 'T11', 'D12', 'T12', 'D13', 'T13', 'D14', 'T14',
                   'D15', 'T15', 'D16', 'T16', 'D17', 'T17', 'D18', 'T18', 'D19', 'T19',
                   'D20', 'T20', 'D21', 'T21', 'D22', 'T22', 'D23', 'T23', 'D24', 'T24',
                   'D25', 'T25', 'D26', 'T26', 'D27', 'T27', 'D28', 'T28'], axis=1)

            loch_list.append(Lochbihler)

    # Create wasko_list (same for both paths)
    print("\n🔄 Creating wasko_list from pairs_list...")
    wasko_list = list()

    for c in range(len(pairs_list)):
        print(f"   Processing pairs dataset {c}/{len(pairs_list)}")
        wasko = pd.DataFrame()
        pairs = pairs_list[c]

        ##### this is for integrating all of the stations together.
        for st in range(len(pairs)):
            if len(pairs[st]) > 0:
                df = pairs[st].copy()
                df['station'] = st
                wasko = pd.concat([wasko, df.drop('DateTime', axis=1).reset_index()])

        wasko = wasko.drop(['st1', 'std1', 'st2', 'std2', 'st3',
               'std3', 'st4', 'std4', 'st5', 'std5', 'st6', 'std6', 'st7', 'std7',
               'st8', 'std8', 'st9', 'std9', 'st10', 'std10', 'st11', 'std11', 'st12',
               'std12', 'st13', 'std13', 'st14', 'std14', 'st15', 'std15', 'st16',
               'std16', 'st17', 'std17', 'st18', 'std18', 'st19', 'std19', 'st20',
               'std20', 'st21', 'std21', 'st22', 'std22', 'st23', 'std23', 'st24',
               'std24', 'st25', 'std25', 'st26', 'std26', 'st27', 'std27', 'st28',
               'std28', 'COUNT', 'max_stz', 'iscentre', 'temp_moment_sum', 'temp_moment_count'], axis=1)

        wasko = wasko[wasko['temp'].notna()]

        wasko_list.append(wasko)

    # since may have two rain field for two different stations at the same time. we will take the maximum one.
    print("\n🔄 Creating wasko_list_unique_date (grouping by DateTime)...")
    wasko_list_unique_date=[]
    for c in range(len(wasko_list)):
        print(f"   Processing wasko dataset {c}: {len(wasko_list[c]):,} records before group by")
        wasko_list_unique_date.append(wasko_list[c].groupby('DateTime').max(numeric_only=True).reset_index())
        print(f"   Processing wasko dataset {c}: {len(wasko_list_unique_date[c]):,} records after group by")

    # Add DateTime_hour and match with wasko
    print("\n🔄 Matching loch_list with wasko_list...")
    for c in range(len(loch_list)):
        loch_list[c]['DateTime_hour'] = pd.to_datetime(loch_list[c]['DateTime']).dt.strftime('%Y-%m-%d %H:00:00')

    for c in range(len(loch_list)):
        loch_list[c]['DateTime_hour'] = pd.to_datetime(loch_list[c]['DateTime_hour']).dt.floor('h')
        loch_list[c]['in_wasko'] = loch_list[c]['DateTime_hour'].isin(wasko_list_unique_date[c]['DateTime'].dt.floor('h').values)

    # Create loch_wasko_list
    print("\n🔄 Creating loch_wasko_list (matched radar-gauge events)...")
    loch_wasko_list = list()
    for c in range(len(loch_list)):

        Lochbihler_wasko = loch_list[c][loch_list[c].in_wasko == True]
        ############### up to now we are just detecting the dates in which wasko and lochbihler have info. we may have more than one object in each date. in the next line we are taking the biggest objects in each time assuming that is the one is matched with gauge stations.
        df, groupby, property = Lochbihler_wasko, 'DateTime', 'area'
        Lochbihler_wasko = find_rows_with_max_property(df, groupby, property)

        wasko_list_unique_date[c].set_index('DateTime', inplace=True)
        Lochbihler_wasko.set_index('DateTime', inplace=True)
        Lochbihler_wasko['RE'] = wasko_list_unique_date[c].RE
        Lochbihler_wasko['t_match_gauge'] = wasko_list_unique_date[c]['temp']
        Lochbihler_wasko['pmax_gauge'] = wasko_list_unique_date[c]['max_precip']
        Lochbihler_wasko['central_station'] = wasko_list_unique_date[c]['station']
        Lochbihler_wasko['sqrt_area'] = np.sqrt(Lochbihler_wasko['area'])

        loch_wasko_list.append(Lochbihler_wasko)

        print(f"   Dataset {c}: {len(Lochbihler_wasko):,} matched events")

    # Summary
    print("\n" + "="*70)
    print("✅ ALL LISTS CREATED SUCCESSFULLY")
    print("="*70)
    print(f"📊 loch_list: {len(loch_list)} datasets")
    for c in range(len(loch_list)):
        print(f"   - loch_list[{c}]: {len(loch_list[c]):,} records, {len(loch_list[c].columns)} columns")

    print(f"\n📊 wasko_list: {len(wasko_list)} datasets")
    for c in range(len(wasko_list)):
        print(f"   - wasko_list[{c}]: {len(wasko_list[c]):,} records")

    print(f"\n📊 wasko_list_unique_date: {len(wasko_list_unique_date)} datasets")
    for c in range(len(wasko_list_unique_date)):
        print(f"   - wasko_list_unique_date[{c}]: {len(wasko_list_unique_date[c]):,} records")

    print(f"\n📊 loch_wasko_list: {len(loch_wasko_list)} datasets")
    for c in range(len(loch_wasko_list)):
        print(f"   - loch_wasko_list[{c}]: {len(loch_wasko_list[c]):,} records")

    # Return rad_all as well (same as loch_list when rad_all is used)
    if rad_all is not None:
        print("\n💡 TIP: loch_list is the same as rad_all (includes all variables!)")
        return loch_list, wasko_list, wasko_list_unique_date, loch_wasko_list, rad_all
    else:
        print("\n💡 TIP: Next time, create rad_all first and pass it to skip concatenation!")
        return loch_list, wasko_list, wasko_list_unique_date, loch_wasko_list, loch_list
