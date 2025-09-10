import xarray as xr
import numpy as np
import zarr
zarr.storage.default_store_version = 2

zarr_path1 = "/store_new/mch/msrad/radar/cart_products_zarr_db.zarr"
zarr_path2 = "/store_new/mch/msrad/radar/cart_products_zarr_db_2.zarr"
output_path = "/store_new/mch/msrad/radar/cart_mch_products_db.zarr"

# Open lazily
ds1 = xr.open_zarr(zarr_path1, chunks={}, consolidated=True, zarr_version=2)
ds2 = xr.open_zarr(zarr_path2, chunks={}, consolidated=True, zarr_version=2)

# Drop attrs to avoid conflicts
ds1 = ds1.reset_coords(drop=True)
ds2 = ds2.reset_coords(drop=True)

# Keep only common variables
common_vars = list(set(ds1.data_vars) & set(ds2.data_vars))
ds1 = ds1[common_vars]
ds2 = ds2[common_vars]

# Concat lazily without alignment
ds_combined = xr.concat(
    [ds1, ds2],
    dim="time",
    data_vars="minimal",
    coords="minimal",
    compat="override",
    join="override"
)

# Remove duplicates and sort
_, index = np.unique(ds_combined.indexes["time"], return_index=True)
ds_combined = ds_combined.isel(time=index)
ds_combined = ds_combined.sortby("time")

# Save lazily
ds_combined.to_zarr(output_path, mode="w", consolidated=True, zarr_version=2)

print(f"Merged dataset saved to {output_path}")
