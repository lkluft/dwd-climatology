#!/usr/bin/env python3
import numcodecs
import numpy as np
import xarray as xr


def get_encoding(dataset):
    numcodecs.blosc.set_nthreads(1)  # IMPORTANT FOR DETERMINISTIC CIDs
    codec = numcodecs.Blosc("zstd", clevel=6)
    delta = numcodecs.Delta("i4")

    return {
        var: {
            "chunks": (12, -1, -1),
            "compressor": codec,
            "filters": [delta],
        }
        for var in dataset.variables
        if var not in dataset.dims
    }

ds = xr.open_mfdataset("data/TT_*_monmean.nc")

ds = ds.assign(temperature=ds.temperature * 10)
ds.temperature.attrs["scale_factor"] = 0.1

ds = ds.assign(temperature=ds.temperature.where(~ds.temperature.isnull(), np.iinfo(np.int32).min)).astype(np.int32)
ds.temperature.attrs["_FillValue"] = np.iinfo(np.int32).min

ds.chunk(time=12).to_zarr("TT_monmean.zarr", encoding=get_encoding(ds), mode="w")
