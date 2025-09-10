import xarray as xr

ZARR_PATH = "/store_new/mch/msrad/radar/cart_products_zarr_db.zarr"
ZARR_PATH_RECHUNKED = "/store_new/mch/msrad/radar/cart_products_zarr_db_rechunked.zarr"
# Open the Zarr file
zarr = xr.open_zarr(ZARR_PATH, consolidated=True)

# Rechunk the dataset to the new chunk size
rechunked_ds = zarr.chunk({"time": 48, "z": 1, "y": 640, "x": 710})

# Write the rechunked dataset to a new Zarr store
rechunked_ds.to_zarr(ZARR_PATH_RECHUNKED, mode="w")

                    
