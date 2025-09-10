#%%

####
# Load zarr
####
#%%
if __name__ == "__main__":
    import xarray as xr
    import netCDF4
    import numpy as np
    import matplotlib.pyplot as plt
    import os
    import geopandas as gpd
    from shapely.geometry import Point
    from shapely import vectorized
    from rasterio.features import geometry_mask
    from dask.distributed import Client
    n_workers = int(os.environ.get("SLURM_NTASKS", 1))  # Default to 1 if not set
    
    # Limit the number of threads to 4 (adjust as needed)
    client = Client(threads_per_worker=1, n_workers=n_workers)

    ZARR_PATH = "/store_new/mch/msrad/radar/cart_products_zarr_db_2.zarr"
    ZARR_PATH2 = "/store_new/mch/msrad/radar/cart_products_zarr_db_no_duplicates.zarr"
    
    # Open the Zarr file
    zarr = xr.open_zarr(ZARR_PATH, consolidated=True)

    # Drop duplicate times
    _, unique_indices = np.unique(zarr['time'], return_index=True)
    ds_clean = zarr.isel(time=unique_indices)

    # Save to a new Zarr store
    ds_clean.to_zarr(ZARR_PATH2, mode="w", safe_chunks = False)

    print("Duplicate times removed and dataset saved as 'cleaned.zarr'")