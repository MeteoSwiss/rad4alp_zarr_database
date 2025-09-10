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

    # Open the Zarr file
    zarr = xr.open_zarr(ZARR_PATH, consolidated=True)

    print("Zarr is read")
    print(len(zarr.time))
    ####
    # Get watershed
    ####

    def mask_watershed(gfile, x, y, xscale = 1.0, yscale = 1.0):
        # 1. Load the GeoJSON polygons
        gdf = gpd.read_file(gfile)
        gdf = gdf.scale(xscale, yscale)
        
        # 3. Create a meshgrid of coordinates
        xx, yy = np.meshgrid(x, y)

        # 1. Combine all polygons into a single MultiPolygon
        multi_polygon = gdf.unary_union

        # 2. Use vectorized contains check
        mask = vectorized.contains(multi_polygon, xx, yy)
        return mask

    mask_carr = mask_watershed('../geodata/Carrera_Buffer_bbox.geojson', zarr.x, zarr.y, 1, 1)
    mask_carr = xr.DataArray(mask_carr, dims=['y', 'x'], name='mask')

    ####
    # Extract data in watershed
    ####
    print("Extracting data")
    ds_carr = zarr.where(mask_carr, drop=True)
    print("Starting netCDF write")
    ds_carr.to_netcdf("carrerabach_Buffer_bbox_extract.nc", engine="netcdf4", compute=True)
