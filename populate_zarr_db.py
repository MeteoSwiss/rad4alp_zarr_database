import os
import glob
import io
import zipfile
import yaml
import argparse
import logging
import cftime
import time
import shutil
import warnings
from pyart.config import get_metadata
from netCDF4 import num2date
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from itertools import chain

import numpy as np
import xarray as xr
import pyart

from zarr.errors import ContainsGroupError

# Suppress the specific UserWarning related to pyproj
warnings.filterwarnings(
    "ignore", 
    message="You will likely lose important projection information when converting to a PROJ string from another format"
)
# Configure logging
logger = logging.getLogger('MSRAD-ZARR')
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

ODIM_H5_FIELD_NAMES = {
    "CHMZCH": "MZCH",
    "CHBZCH": "BZCH",
    "CHRZC": "RZC",  # RZC grid product
    "CHRZF": "RZF",
    "CHCPC_00005": "CPC_0005",
    "CHCPCH_00005": "CPC_0005",
    "CHCPC_00060": "CPC_0060",
    "CHCPCH_00060": "CPC_0060",
    "CHHZTH": "HZT",
    "CHCZC": "CZC",
    "CHHZC": "HZC",
    "CHEZC_015": "EZC_015",
    "CHEZC_020": "EZC_020",
    "CHEZC_045": "EZC_045",
    "CHEZC_050": "EZC_050",
}

PATTERN_EZC = {
    'EZC_015': '.815',
    'EZC_020': '.820',
    'EZC_045': '.845',
    'EZC_050': '.850'
}

def fast_to_xarray(grid, lat = None, lon = None):
    if lat is None or lon is None:
        lon, lat = grid.get_point_longitude_latitude()
    z = grid.z["data"]
    y = grid.y["data"]
    x = grid.x["data"]

    time = np.array([num2date(grid.time["data"][0], grid.time["units"])])

    ds = xr.Dataset()
    for field in list(grid.fields.keys()):
        field_data = grid.fields[field]["data"]
        data = xr.DataArray(
            np.ma.expand_dims(field_data, 0),
            dims=("time", "z", "y", "x"),
            coords={
                "time": (["time"], time),
                "z": (["z"], z),
                "lat": (["y", "x"], lat),
                "lon": (["y", "x"], lon),
                "y": (["y"], y),
                "x": (["x"], x),
            },
        )
        for meta in list(grid.fields[field].keys()):
            if meta != "data":
                data.attrs.update({meta: grid.fields[field][meta]})

        ds[field] = data
        ds.lon.attrs = [
            ("long_name", "longitude of grid cell center"),
            ("units", "degree_E"),
            ("standard_name", "Longitude"),
        ]
        ds.lat.attrs = [
            ("long_name", "latitude of grid cell center"),
            ("units", "degree_N"),
            ("standard_name", "Latitude"),
        ]

        ds.z.attrs = get_metadata("z")
        ds.y.attrs = get_metadata("y")
        ds.x.attrs = get_metadata("x")

        ds.z.encoding["_FillValue"] = None
        ds.lat.encoding["_FillValue"] = None
        ds.lon.encoding["_FillValue"] = None
        ds.close()
    return ds, lat, lon
    
class ZarrProcessor:
    def __init__(self, config_file, delete = False):
        
        self.read_config(config_file)
        self.base_path = self.config['BASE_PATH']
        self.zarr_path = self.config['ZARR_PATH']
        self.products = self.config['PRODUCTS']
        
        if delete and os.path.exists(self.zarr_path):
            myval = input(f"This will delete the database at {self.zarr_path}!, Y/N!")
            if myval == "Y":
                 self.delete_zarr()
            
        self._get_avail_timesteps()
    
    def read_config(self, config_file):
        with open(config_file, 'r') as stream:
            self.config = yaml.safe_load(stream)

    def _get_avail_timesteps(self):
        self.avail_timesteps = []
        if os.path.exists(self.zarr_path):
            logger.info("Opening existing zarr archive to find avail. timesteps")
            zarr = xr.open_zarr(self.zarr_path, consolidated=True, chunks="auto")
            self.avail_timesteps  = zarr.time.data
            logger.info(f"Min avail. timestep {self.avail_timesteps[0]}")
            logger.info(f"Max avail. timestep {self.avail_timesteps[-1]}")
    
    def process_day(self, date):
        datasets = self._process_products_in_parallel(date)
        if not datasets:
            return

        datasets = [ds for ds in datasets if ds]
        datasets = self._find_and_align_common_lat_lon(datasets)
        
        logger.info("Performing interpolation to common time...")
        time_ref = self.create_time_ref(date)
        datasets_interp = [ds.interp(time=time_ref, method="nearest") for ds in datasets]
            
        merged_ds = xr.merge(datasets_interp)
        merged_ds = self._add_missing_vars(merged_ds)
        self._write_to_zarr(merged_ds)

    def create_time_ref(self, date):
        start =  datetime.strptime(self.config["TIME_REF"]["TSTART"], "%H%M")
        start_time = datetime(date.year, date.month, date.day, start.hour, start.minute)
        end =  datetime.strptime(self.config["TIME_REF"]["TEND"], "%H%M")
        end_time = datetime(date.year, date.month, date.day, end.hour, end.minute)
        time_ref = []
        ct = start_time
        while ct <= end_time:
            ct += timedelta(minutes = self.config["TIME_REF"]["TSTEP"])
            time_ref.append(ct)
        # Convert to cftime.DatetimeGregorian as it is needed by xarray
        time_ref = [
            cftime.DatetimeGregorian(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second) 
            for dt in time_ref
        ]
        
        return time_ref
    
    def _process_products_in_parallel(self, date):        
        results = []
        with ThreadPoolExecutor(max_workers=self.config['N_WORKERS']) as executor:
            futures = []
            for product_type in self.products:
                dirname = os.path.join(self.base_path[product_type], str(date.year), date.strftime('%y%j'))
                if not os.path.exists(dirname):
                    return results
                for product in self.products[product_type]:
                    product_short = product
                    if "EZC" in product_short:
                        product_short = "EZC"
                    elif "CPCH" in product_short:
                        product_short = "CPCH"
                    elif "CPC" in product_short:
                        product_short = "CPC"
                    pattern = os.path.join(dirname, f"{product_short}*")
                    files = glob.glob(pattern)

                    if 'CPC' in product:
                        files = [f for f in files if 'rda' not in f]

    
                    if files:
                        futures.append(executor.submit(self._process_single_zip, files[0], product, product_type))

            for future in futures:
                results.append(future.result())

        return results

    def _process_single_zip(self, filename, product, product_type):
        iscpc = 'CPC' in product
        isezc = 'EZC' in product
        ishzc = 'HZT' in product

        # These two are obtained by data
        lat = None
        lon = None 
        datasets = []
        logger.info(f"Processing file {filename}")
        try:
            with zipfile.ZipFile(filename, 'r') as z:
                for fname in z.namelist():
                    if product_type == "HDF5" and not fname.endswith(('.h5', '.hdf5')):
                        continue
                    if (product == "CPC_0005" or product == "CPCH_0005") and '00005.' not in fname:
                        continue
                    if (product == "CPCH_0060" or product == "CPCH_0060") and '00060.' not in fname:
                        continue
                    if isezc and PATTERN_EZC[product] not in fname:
                        continue
                    if ishzc and '.800' not in fname:
                        continue
                    if product == "NZC" and '.800' not in fname:
                        continue
                    with z.open(fname) as file_in_zip:
                        file_like_object = io.BytesIO(file_in_zip.read())
                        try:
                            if product_type == "HDF5":
                                ds, lat, lon = fast_to_xarray(pyart.aux_io.read_odim_grid_h5(
                                    file_like_object, field_names=ODIM_H5_FIELD_NAMES, time_ref='end'
                                ), lat = lat, lon = lon)
                            elif product_type == "METRANET":
                                # For metranet we need to read from file                            
                                with open("temp", "wb") as temp_file:
                                    temp_file.write(file_like_object.getbuffer())

                                ds, lat, lon = fast_to_xarray(pyart.aux_io.read_cartesian_metranet(
                                    "temp"
                                ), lat = lat, lon = lon)
                                if product == "NZC":
                                    ds=ds.rename(name_dict={'thunderstorm_forecast':'NZC'})
                                os.remove("temp")
                            # Check whether already in file
                            if ds.time.data[0] in self.avail_timesteps:
                                logger.info(f"Timestep {ds.time.data[0]} already in database, skipping!")
                                continue
                            ds = self._process_dataset(ds, fname, iscpc)
                            datasets.append(ds)
                        except Exception as e:
                            logger.warning(f"Error processing {fname}: {e}")
                output = xr.concat(datasets, "time") if datasets else None
                if not output is None:
                    # Remove duplicates along time
                    output = output.sel(time=~output["time"].to_index().duplicated())
        except (PermissionError, IOError):
            output = None
            
        return output

    def _process_dataset(self, ds, filename, iscpc):
        ds["time"].encoding["dtype"] = "float64"
        ds = _round_coordinates(ds)
        ds = _convert_byte_attrs_to_str(ds)
        if iscpc:
            ds = _fix_time_cpc(filename, ds)
        return ds

    def _add_missing_vars(self, ds):
        
        all_products = list(chain.from_iterable(self.products.values()))
        existing_var = next((v for v in all_products if v in ds.variables), None)
        if not existing_var:
            return ds

        for var in all_products:
            if 'CPCH' in var:
                # specificity for CPCH, as the file name is CPCH but the 
                # variable name is CPC
                var = var.replace('CPCH', 'CPC')
            if var not in ds.variables:
                ds[var] = xr.DataArray(
                    np.full_like(ds[existing_var], np.nan),
                    dims=ds[existing_var].dims,
                    coords=ds.coords,
                )
        for var in ds.variables:
            # Avoid crash in zarr writing
            if '_FillValue' in ds.variables[var].attrs:
                del ds.variables[var].attrs['_FillValue']
        
        return ds

    def _find_and_align_common_lat_lon(self, datasets):
        common_lat = datasets[0]['lat'].values
        common_lon = datasets[0]['lon'].values
        common_x = datasets[0]['x'].values
        common_y = datasets[0]['y'].values

        for i, ds in enumerate(datasets):
            ds['lat'].values = common_lat
            ds['lon'].values = common_lon
            ds = ds.assign_coords({'x': common_x, 'y': common_y})
            datasets[i] = ds
            
        return datasets

    def _write_to_zarr(self, ds):
        ds_chunked = ds.chunk(self.config["CHUNK_SIZES"])
        if os.path.exists(self.zarr_path):
            ds_chunked.to_zarr(self.zarr_path, mode="a", append_dim="time", safe_chunks = False)
        else:
            ds_chunked.to_zarr(self.zarr_path, safe_chunks = False)

    def process_range(self, start_date, end_date):

        # Create date list
        days = [(start_date + timedelta(days=i)).date() for i in range((end_date - start_date).days + 1)]
        logger.info(f"Retrieving products {self.products}")
        logger.info(f"for time range {days[0]} to {days[-1]}")
        for day in sorted(days):
            logger.info(f"Processing day {day}")
            self.process_day(day)

    def delete_zarr(self):
        logger.info(f"Deleting zarr file {self.zarr_path}!")
        shutil.rmtree(self.zarr_path)
        
# Helping functions
def _fix_time_cpc(filename, ds):
    if "_00005." in filename:
        tf = datetime.strptime(filename.split('_00005.')[0][3:-1], '%y%j%H%M')
    elif "_00060." in filename:
        tf = datetime.strptime(filename.split('_00060.')[0][3:-1], '%y%j%H%M')
    time_file = cftime.DatetimeGregorian(tf.year, tf.month, tf.day, 
                                         tf.hour, tf.minute, tf.second)
    
    time_data = ds.time.data[0]
    if time_data != time_file:
        ds = ds.assign_coords({'time' : [time_file]})
    return ds

def _round_coordinates(ds, precision=3):
    ds.lat.data = np.round(ds.lat.data, precision)
    ds.lon.data = np.round(ds.lon.data, precision)
    return ds

def _convert_byte_attrs_to_str(ds):
    ds.attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in ds.attrs.items()}
    for var in ds.variables:
        ds[var].attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in ds[var].attrs.items()}
    return ds
    
def parse_arguments():
    parser = argparse.ArgumentParser(description="Process radar data with the given configuration and time range.")
    parser.add_argument('--cfgpath', required=True, type=str, help="Path to the configuration file.")
    parser.add_argument('--starttime', required=True, type=lambda s: datetime.strptime(s, '%Y%m%d'), help="Start date (YYYYMMDD).")
    parser.add_argument('--endtime', required=True, type=lambda s: datetime.strptime(s, '%Y%m%d'), help="End date (YYYYMMDD).")
    parser.add_argument('--delete', action='store_true')
    return parser.parse_args()

def main():
    args = parse_arguments()
    logger.info("Running with arguments {args}")
    processor = ZarrProcessor(args.cfgpath, args.delete)
    processor.process_range(args.starttime, args.endtime)
    
if __name__ == "__main__":
    main()
