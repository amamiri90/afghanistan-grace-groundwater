#!/usr/bin/env python3
"""
How three input files of the study were cut from the global downloads
=====================================================================
You do not need this script to repeat the paper: its results are already in the folder data.
It is here to show how they were made, and to renew them when new months appear.

    data/grace/JPL_afghanistan.nc                 from GRCTellus.JPL.*.nc (NASA PO.DAAC, doi:10.5067/TEMSC-3JC634)
    data/gldas_basin_components_anomaly_mm.csv    from the monthly GLDAS-2.1 files Noah 0.25 degree, VIC 1 degree and CLSM 1 degree
    data/gldas_clsm_layers_basin_mm.csv           from the same CLSM files: root zone and full profile

The global files need a free NASA Earthdata account and are downloaded by hand or with NASA's own tools. Put them like this:

    downloads/GRCTellus.JPL.200204_YYYYMM.GLO.RL06.3M.MSCNv04CRI.nc
    downloads/gldas_noah/*.nc    downloads/gldas_vic/*.nc    downloads/gldas_clsm/*.nc

    python prepare/cut_global_files.py path/to/downloads
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import afghanistan_groundwater as afg

SOIL = {"gldas_noah": ["SoilMoi0_10cm_inst", "SoilMoi10_40cm_inst", "SoilMoi40_100cm_inst", "SoilMoi100_200cm_inst"],
        "gldas_vic": ["SoilMoi0_30cm_inst", "SoilMoi_depth2_inst", "SoilMoi_depth3_inst"],
        "gldas_clsm": ["SoilMoist_P_inst"]}                # the profile already holds the surface layer and the root zone


def cut_jpl(path):
    """Afghanistan and its surroundings, millimetres instead of centimetres."""
    with xr.open_dataset(path, decode_times=False) as ds:
        lat, lon = ds["lat"].values, ds["lon"].values
        la, lo = np.where((lat > 22) & (lat < 47))[0], np.where((lon > 42) & (lon < 82))[0]
        v = ds["lwe_thickness"].isel(lat=la, lon=lo).values
        v = np.where(np.abs(v) > 9000, np.nan, v) * 10     # -99999 means no data
        units = str(ds["time"].attrs.get("units", ds["time"].attrs.get("Units", "days since 2002-01-01")))
        times = pd.Timestamp(units.split("since")[1].strip().rstrip("Z")) + pd.to_timedelta(ds["time"].values, unit="D")
    out = xr.Dataset({"tws": (("time", "lat", "lon"), v)}, coords={"time": pd.DatetimeIndex(times).normalize(), "lat": lat[la], "lon": lon[lo]},
                     attrs={"source": "JPL RL06.3Mv04 CRI mascons, doi:10.5067/TEMSC-3JC634"})
    out.to_netcdf(afg.DATA / "grace" / "JPL_afghanistan.nc", encoding={"tws": {"zlib": True, "complevel": 5, "dtype": "float32"}})


def basin_means(folder, layers):
    """Monthly basin means in mm for sums of layers: {name: [variables]}."""
    geom, _ = afg.load_basins()
    weights, months, cols = None, [], {}
    for f in sorted(folder.glob("*.nc")):
        with xr.open_dataset(f) as ds:
            ds = ds.load()
        if weights is None:
            weights = afg.basin_weights(ds["lat"].values, ds["lon"].values, geom)
        months.append(pd.Timestamp(ds["time"].values[0]).to_period("M"))
        for name, variables in layers.items():
            v = sum(ds[x].values[0] for x in variables)
            for b in afg.BASINS:
                k = np.where(np.isnan(v), 0, weights[b])
                cols.setdefault(f"{name}|{b}", []).append(np.nansum(v * k) / k.sum())
    return pd.DataFrame(cols, index=pd.PeriodIndex(months, freq="M", name="month"))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    here = Path(sys.argv[1])
    jpl = sorted(here.glob("GRCTellus.JPL*.nc"))
    if jpl:
        cut_jpl(jpl[-1])
        print("JPL mascons cut from", jpl[-1].name)
    if all((here / m).is_dir() for m in SOIL):
        parts = [basin_means(here / m, {"soil": s, "swe": ["SWE_inst"], "canopy": ["CanopInt_inst"]}).add_prefix(f"{m}|") for m, s in SOIL.items()]
        afg.anomaly(pd.concat(parts, axis=1)).to_csv(afg.DATA / "gldas_basin_components_anomaly_mm.csv", float_format="%.3f")
        layers = {"rootzone": ["SoilMoist_RZ_inst"], "profile": ["SoilMoist_P_inst"], "swe": ["SWE_inst"], "canopy": ["CanopInt_inst"]}
        basin_means(here / "gldas_clsm", layers).to_csv(afg.DATA / "gldas_clsm_layers_basin_mm.csv", float_format="%.3f")
        print("GLDAS basin means written")


if __name__ == "__main__":
    main()
