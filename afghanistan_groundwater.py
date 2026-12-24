#!/usr/bin/env python3
"""
Groundwater storage in Afghanistan's five river basins from GRACE and GRACE-FO, 2002-2026
=========================================================================================
Makes the tables and figures of

    Amiri, A.M.: Groundwater, glacier ice or dry soil? GRACE storage loss in Afghanistan's five river basins, 2002-2026

Run it without options:   python afghanistan_groundwater.py
It reads the folder data, which lies beside this file, and writes to the folder results. It takes two to ten minutes.
Then run supplementary_checks.py for the wells, the surface water and the other checks.

Packages:   python -m pip install -r requirements.txt

Method in short
    groundwater = total storage (GRACE) - soil, snow and canopy water (land model) - glacier mass (WGMS)
    Every trend is a Sen slope on calendar time. Its significance is judged against thousands of
    trendless series with the same month-to-month persistence, the same missing months and the same
    removal of the seasonal cycle, because ordinary Mann-Kendall calls most such series "significant".
"""
import json
import math
import platform
import sys
import time
import warnings
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import shapely
    import xarray as xr
    from scipy.signal import lfilter
    from scipy.stats import norm, t as student
    from shapely.geometry import shape
    from statsmodels.tsa.seasonal import STL
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patheffects import withStroke
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as Path2D
except ImportError as missing:
    sys.exit(f"A package is missing ({missing.name}). Install the packages first:\n"
             f'"{sys.executable}" -m pip install -r requirements.txt')
if int(shapely.__version__.split(".")[0]) < 2:
    sys.exit(f'shapely is too old:\n"{sys.executable}" -m pip install --upgrade shapely')
warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "results"

# ------------------------------------------------------------------ settings
BASINS = ["Kabul", "Panj-Amu", "Northern", "Harirud-Murghab", "Helmand"]
MONTHS = pd.period_range("2002-04", "2026-09", freq="M")
BASE = ("2004-01", "2009-12")                              # anomalies are departures from this mean
PERIODS = {"2002-2021": ("2002-04", "2021-10"),            # the period of Daqiq et al. (2023)
           "2002-2026": ("2002-04", "2026-09")}
MISSIONS = {"GRACE 2002-2017": ("2002-04", "2017-06"), "GRACE-FO 2018-2026": ("2018-06", "2026-09")}
RADII = (0, 100, 150, 200, 250, 300)                       # km: how far GRACE spreads a glacier's signal
R_MAIN = 150
GLACIER_ERROR = 0.30                                       # 1 sigma of the glacier term, as a share of it
N_SIM, N_DRAWS, SEED = 4000, 20000, 2026
EARTH = 6371.0


# ------------------------------------------------------------------ grids and basins
def load_basins():
    gj = json.loads((DATA / "afghanistan_five_basins.geojson").read_text(encoding="utf-8"))
    geom = {f["properties"]["basin"]: shape(f["geometry"]) for f in gj["features"]}
    area = pd.Series({f["properties"]["basin"]: f["properties"]["area_km2"] for f in gj["features"]})
    return geom, area.reindex(BASINS)


def basin_weights(lat, lon, geom, sub=20):
    """Share of each grid cell inside each basin (sub x sub test points a cell), times the cell's relative area."""
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    off = (np.arange(sub) + 0.5) / sub - 0.5
    out = {}
    for b in BASINS:
        g = geom[b]
        shapely.prepare(g)
        x0, y0, x1, y1 = g.bounds
        w = np.zeros((lat.size, lon.size))
        for i in np.where((lat > y0 - dlat) & (lat < y1 + dlat))[0]:
            for j in np.where((lon > x0 - dlon) & (lon < x1 + dlon))[0]:
                yy, xx = np.meshgrid(lat[i] + off * dlat, lon[j] + off * dlon, indexing="ij")
                w[i, j] = shapely.contains_xy(g, xx.ravel(), yy.ravel()).mean()
        out[b] = w * np.cos(np.radians(lat))[:, None]
    return out


def month_labels(times):
    """Calendar month of each solution. If two fall in one month, one moves to the free neighbouring month."""
    t = pd.DatetimeIndex(times)
    lab = [d.to_period("M") for d in t]
    for k in range(1, len(lab)):
        if lab[k] == lab[k - 1]:
            if (k < 2 or lab[k - 2] < lab[k - 1] - 1) and t[k - 1].day <= 5:
                lab[k - 1] = lab[k - 1] - 1
            else:
                lab[k] = lab[k] + 1
    if len(set(lab)) != len(lab):
        raise ValueError("two solutions fall in the same month")
    return pd.PeriodIndex(lab, freq="M")


def anomaly(df):
    return df - df.loc[BASE[0]:BASE[1]].mean()


def load_grace(geom):
    """Basin means of total water storage (mm) for every GRACE solution in data/grace."""
    series, weights, grids = {}, {}, {}
    for k in ("GSFC", "CSR", "COST-G", "GFZ", "JPL"):
        with xr.open_dataset(DATA / "grace" / f"{k}_afghanistan.nc") as ds:
            ds = ds.load()
        lat, lon = ds["lat"].values, ds["lon"].values
        key = (lat.size, lon.size, float(lat[0]), float(lon[0]))
        if key not in weights:
            weights[key] = basin_weights(lat, lon, geom)
        w, lab = weights[key], month_labels(ds["time"].values)
        mean = lambda v: anomaly(pd.DataFrame({b: np.nansum(v * w[b], axis=(1, 2)) / w[b].sum() for b in BASINS},
                                              index=lab).reindex(MONTHS))
        series[k] = mean(ds["tws"].values)
        if "leakage" in ds:
            series[k + " leakage-corrected"] = mean(ds["tws"].values - ds["leakage"].values)
        grids[k] = (lat, lon, ds["tws"].values, lab, w)
    return series, grids


# ------------------------------------------------------------------ land models
def load_land_models():
    """Soil + snow + canopy water (mm, anomalies) per model: three from GLDAS-2.1, two from the Earth Engine table."""
    t = pd.read_csv(DATA / "gldas_basin_components_anomaly_mm.csv", index_col="month")
    t.index = pd.PeriodIndex(t.index, freq="M")
    t = t.reindex(MONTHS)
    models = {n: anomaly(pd.DataFrame({b: sum(t[f"gldas_{k}|{c}|{b}"] for c in ("soil", "swe", "canopy")) for b in BASINS}))
              for k, n in (("noah", "GLDAS Noah"), ("vic", "GLDAS VIC"), ("clsm", "GLDAS CLSM"))}
    g = pd.read_csv(DATA / "afghanistan_basin_storage_gee.csv")
    g["month"] = pd.PeriodIndex(g["month"], freq="M")

    def wide(product, col):
        d = g[g["product"] == product].pivot_table(index="month", columns="basin", values=col, aggfunc="first")
        return d.reindex(index=MONTHS, columns=BASINS).astype(float)
    models["FLDAS Noah"] = anomaly(wide("FLDAS", "soil_mm") + wide("FLDAS", "swe_mm"))
    models["ERA5-Land"] = anomaly(wide("ERA5L", "soil_mm") + wide("ERA5L", "swe_mm") + wide("ERA5L", "canopy_mm"))
    yearly = wide("ERA5L", "soil_deep_mm").groupby(MONTHS.year).mean()      # ERA5 itself jumps here in 2010 and 2015
    steps = yearly.diff().abs()
    print("ERA5-Land deep soil, largest yearly step / typical step:", (steps.max() / steps.median()).round(1).to_dict())
    comparison = anomaly(wide("GLDAS22", "gws_mm"))
    return models, comparison


def era5_since_2015():
    """ERA5 soil and snow water, for comparison only and only from 2015 on: its deep soil layer jumps in 2010 and 2015,
    where ERA5's production streams join. It is not driven by the GPCP rainfall that all GLDAS-2.1 models share."""
    e = pd.read_csv(DATA / "era5_soil_snow_since_2015_basin_mm.csv", index_col="month")
    e.index = pd.PeriodIndex(e.index, freq="M")
    e = pd.DataFrame({b: e[f"soil_0_100cm|{b}"] + e[f"soil_100_289cm|{b}"] + e[f"snow|{b}"] for b in BASINS})
    return (e - e.mean()).reindex(MONTHS)


# ------------------------------------------------------------------ glaciers
def glacier_terms(geom):
    """Cumulative glacier mass over each basin (mm) as GRACE would see it, for several smoothing radii."""
    t = pd.read_csv(DATA / "glacier_mass_change_Gt_quarter_degree.csv")
    years = [int(c) for c in t.columns if c.isdigit()]
    glat, glon = np.arange(26.125, 46, 0.25), np.arange(58.125, 84, 0.25)
    cell = (np.radians(0.25) * EARTH) ** 2 * np.cos(np.radians(glat))[:, None] * np.ones(glon.size)
    w = basin_weights(glat, glon, geom)
    iy, ix = np.searchsorted(glat, t["lat"] - 1e-6), np.searchsorted(glon, t["lon"] - 1e-6)
    la, lo = np.radians(glat)[:, None], np.radians(glon)[None, :]
    out, yearly = {}, {}
    for r in RADII:
        resp = {b: np.zeros(len(t)) for b in BASINS}                       # mm over the basin per Gt in the cell
        for n, (i, j) in enumerate(zip(iy, ix)):
            if r == 0:
                k = np.zeros_like(cell)
                k[i, j] = 1e6 / cell[i, j]
            else:                                                          # Gaussian, half weight at r km
                a = math.log(2) / (1 - math.cos(r / EARTH))
                cosd = np.sin(la[i]) * np.sin(la) + np.cos(la[i]) * np.cos(la) * np.cos(lo - lo[0, j])
                k = 1e6 * np.exp(-a * (1 - cosd)) / (2 * np.pi * (1 - math.exp(-2 * a)) / a * EARTH ** 2)
            for b in BASINS:
                resp[b][n] = (k * w[b]).sum() / w[b].sum()
        ann = pd.DataFrame({b: [(t[str(y)] * resp[b]).sum() for y in years] for b in BASINS}, index=years)
        for y in range(years[-1] + 1, MONTHS[-1].year + 1):                # no data yet: mean of the last ten years
            ann.loc[y] = ann.loc[years[-1] - 9:years[-1]].mean()
        cum = pd.DataFrame({b: np.cumsum([ann.loc[p.year + (p.month >= 10), b] / 12 for p in MONTHS]) for b in BASINS},
                           index=MONTHS)
        out[r], yearly[r] = anomaly(cum), ann
    return out, yearly


# ------------------------------------------------------------------ maps: trend, leakage, spatial support
def trend_map(lat, lon, v, lab, w):
    """Trend of every cell (mm a year) by least squares, with yearly and half-yearly cycles."""
    keep = (lab >= MONTHS[0]) & (lab <= MONTHS[-1])
    t = np.array([(p.year - 2002) + (p.month - 0.5) / 12 for p in lab])[keep]
    X = np.column_stack([np.ones_like(t), t] + [f(2 * np.pi * k * t) for k in (1, 2) for f in (np.cos, np.sin)])
    return lat, lon, np.linalg.lstsq(X, np.nan_to_num(v[keep]).reshape(keep.sum(), -1), rcond=None)[0][1].reshape(v.shape[1:])


def spread(lat, lon, field, radius):
    """Gaussian smoothing on the sphere; the weight falls to one half at `radius` km."""
    a = math.log(2) / (1 - math.cos(radius / EARTH))
    la, lo = np.radians(lat), np.radians(lon)
    cell = np.radians(abs(lat[1] - lat[0])) * np.radians(abs(lon[1] - lon[0])) * EARTH ** 2 * np.cos(la)[:, None]
    out = np.zeros_like(field)
    for i in range(lat.size):
        for k in range(lat.size):
            half = np.exp(-a * (1 - (np.sin(la[i]) * np.sin(la[k]) + np.cos(la[i]) * np.cos(la[k]) * np.cos(lo - lo[0]))))
            if half[0] > 1e-6:
                out[i] += np.convolve((field * cell)[k], np.concatenate([half[::-1], half[1:]]))[lo.size - 1:2 * lo.size - 1]
    return out / (2 * np.pi * (1 - math.exp(-2 * a)) / a * EARTH ** 2)


def leakage_table(lat, lon, trend, w):
    """If the CSR trend map were the truth, how much of each basin's trend would come from outside Afghanistan?"""
    dry = np.cos(np.radians(lat))[:, None]
    inside = sum(w[b] for b in BASINS) / dry
    mean = lambda f: {b: float((f * w[b]).sum() / w[b].sum()) for b in BASINS}
    rows = [{"radius_km": 0, "part": "CSR trend itself", **mean(trend)}]
    for r in (150, 200, 300):
        rows += [{"radius_km": r, "part": "from outside Afghanistan", **mean(spread(lat, lon, trend * (1 - inside), r))},
                 {"radius_km": r, "part": "from inside Afghanistan", **mean(spread(lat, lon, trend * inside, r))}]
    return pd.DataFrame(rows)


def support_table(grids):
    """How many independent series a basin holds: participation ratio of the cell series' principal components."""
    rows = []
    for k, (lat, lon, v, lab, w) in grids.items():
        keep = (lab >= MONTHS[0]) & (lab <= MONTHS[-1])
        for b in BASINS + ["All five basins"]:
            q = sum(w[x] for x in BASINS) if b == "All five basins" else w[b]
            use = q > 0
            x = v[keep][:, use] * np.sqrt(q[use])
            e = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
            rows.append({"grace": k, "basin": b, "grid_cells": int(use.sum()), "independent_series": e.sum() ** 2 / (e ** 2).sum(),
                         "share_of_first_pct": 100 * e[0] / e.sum()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ trend tests
class TrendTest:
    """Sen slope and Mann-Kendall for monthly series with gaps, calibrated for persistence.

    Filling gaps and removing the seasonal cycle (STL, period 12) are linear steps, so they are kept as one matrix
    and applied to every simulated series exactly as to the data."""

    def __init__(self, observed, n_sim=N_SIM, seed=7):
        self.obs = np.asarray(observed, bool)
        n, idx = self.obs.size, np.where(self.obs)[0]
        self.n, self.m = n, idx.size
        self.t = idx / 12.0
        fill = np.array([np.interp(np.arange(n), idx, e) for e in np.eye(self.m)]).T
        eye = np.eye(n)
        deseason = np.column_stack([eye[:, k] - STL(eye[:, k], period=12).fit().seasonal for k in range(n)])
        self.M = (deseason @ fill)[self.obs]
        self.i, self.j = np.triu_indices(self.m, 1)
        self.dt = self.t[self.j] - self.t[self.i]
        self.pair = np.where(np.diff(idx) == 1)[0]                         # consecutive observed months
        self.sd_s = math.sqrt(self.m * (self.m - 1) * (2 * self.m + 5) / 18)
        self.rho = np.round(np.arange(0, 0.981, 0.02), 2)
        eps = np.random.default_rng(seed).standard_normal((n_sim, n + 300))
        tc = self.t - self.t.mean()
        self.null, self.r1, self.spread = [], [], []
        for r in self.rho:
            x = self.simulate(eps, r)
            self.null.append(np.sort(self.z(x)))
            e = x - x.mean(1, keepdims=True)
            slope = e @ tc / (tc ** 2).sum()
            e = e - slope[:, None] * tc
            v = (e ** 2).mean(1)
            self.spread.append(np.std(slope / np.sqrt(v)))
            self.r1.append(((e[:, self.pair] * e[:, self.pair + 1]).mean(1) / v).mean())

    def simulate(self, eps, r):
        e = eps * math.sqrt(1 - r ** 2)
        e[:, 0] = eps[:, 0]
        return lfilter([1.0], [1.0, -r], e, axis=1)[:, 300:][:, self.obs] @ self.M.T

    def z(self, x):
        """Absolute Mann-Kendall Z for each row of x."""
        x = np.atleast_2d(x).astype("float32")
        up = np.zeros(x.shape[0], dtype="int64")
        for k in range(1, self.m):
            up += np.count_nonzero(x[:, k:] > x[:, :-k], axis=1)
        s = 2 * up - self.m * (self.m - 1) // 2
        return np.abs(s - np.sign(s)) / self.sd_s

    def persistence(self, resid):
        r1 = (resid[self.pair] * resid[self.pair + 1]).mean() / (resid ** 2).mean()
        return float(np.interp(r1, self.r1, self.rho))                     # undoes the bias of r1 in such series

    def run(self, y):
        x = self.M @ np.asarray(y, float)[self.obs]
        slope = float(np.median((x[self.j] - x[self.i]) / self.dt))
        z = float(self.z(x)[0])
        e = x - slope * self.t
        e -= e.mean()
        rho = self.persistence(e)
        k = min(int(np.searchsorted(self.rho, rho, side="right")) - 1, len(self.rho) - 2)
        w = (rho - self.rho[k]) / (self.rho[k + 1] - self.rho[k])
        p = [(1 + q.size - np.searchsorted(q, z, side="left")) / (q.size + 1) for q in self.null[k:k + 2]]
        c = [np.quantile(q, 0.95) for q in self.null[k:k + 2]]
        s = (1 - w) * self.spread[k] + w * self.spread[k + 1]
        return {"trend": slope, "se": float(s * math.sqrt((e ** 2).mean())), "persistence": rho, "Z": z,
                "Z_needed": (1 - w) * c[0] + w * c[1], "p": (1 - w) * p[0] + w * p[1], "p_plain_MK": float(2 * norm.sf(z))}

    def one_break(self, y, seed=5, margin=4.0):
        """Does the slope change once, at an unknown date? The p value allows for the search and for persistence."""
        x = self.M @ np.asarray(y, float)[self.obs]
        t, n = self.t, self.m
        dates = np.arange(margin, t[-1] - margin, 1 / 12)
        X0 = np.column_stack([np.ones(n), t])
        q0, _ = np.linalg.qr(X0)
        h = np.maximum(0, t[None, :] - dates[:, None])
        h = h - (h @ q0) @ q0.T
        h /= np.linalg.norm(h, axis=1, keepdims=True)

        def sup_f(v):
            e = np.atleast_2d(v)
            e = e - (e @ q0) @ q0.T
            gain = (e @ h.T) ** 2
            best = gain.max(1)
            return best / ((e ** 2).sum(1) - best) * (n - 3), gain.argmax(1)
        f, k = sup_f(x)
        X1 = np.column_stack([X0, np.maximum(0, t - dates[k[0]])])
        beta = np.linalg.lstsq(X1, x, rcond=None)[0]
        e = x - X1 @ beta
        eps = np.random.default_rng(seed).standard_normal((N_SIM, self.n + 300))
        sim = self.simulate(eps, self.persistence(e))
        f0, _ = sup_f(sim)
        boot = X1 @ beta + sim[:1500] * e.std() / sim[:1500].std(1, keepdims=True)
        kb = sup_f(boot)[1]
        name = lambda years: str(MONTHS[0] + int(round(years * 12)))
        return {"p": (1 + (f0 >= f[0]).sum()) / (N_SIM + 1), "date": name(dates[k[0]]),
                "date_5pct": name(np.quantile(dates[kb], 0.05)), "date_95pct": name(np.quantile(dates[kb], 0.95)),
                "trend_before": beta[1], "trend_after": beta[1] + beta[2]}


# ------------------------------------------------------------------ main
class Log:
    """Sends everything that is printed to the screen and keeps a copy for results/run_log.txt."""

    def __init__(self, screen):
        self.screen, self.text = screen, []

    def write(self, s):
        self.text.append(s)
        return self.screen.write(s)

    def __getattr__(self, name):
        return getattr(self.screen, name)


def main():
    t0 = time.time()
    if not (DATA / "grace").is_dir():
        sys.exit("Cannot find the folder data. It must lie beside this script.")
    OUT.mkdir(exist_ok=True)
    log = sys.stdout = Log(sys.stdout)
    print(f"Afghanistan groundwater, run on {pd.Timestamp.now():%d %B %Y}\nPython {platform.python_version()}, "
          f"numpy {np.__version__}, pandas {pd.__version__}, xarray {xr.__version__}, shapely {shapely.__version__}, matplotlib {matplotlib.__version__}")
    geom, area = load_basins()
    tws, grids = load_grace(geom)
    land, gldas22 = load_land_models()
    ice, ice_year = glacier_terms(geom)
    products = [p for p in ("GSFC", "CSR", "JPL", "COST-G") if p in tws]      # GFZ is part of COST-G: sensitivity only
    print(f"GRACE solutions: {', '.join(products)}\nLand models: {', '.join(land)}")
    for k in products + ["GFZ"]:
        seen = tws[k].dropna().index
        print(f"   {k}: {seen.min()} to {seen.max()}, {len(seen)} months with data")

    # ---- calibration, once per period (the missing months are the same in every solution)
    print("Calibrating the trend test (about a minute) ...")
    windows = {**PERIODS, **MISSIONS}
    test = {}
    for name, (a, c) in windows.items():
        seen = pd.concat([d.loc[a:c].notna().all(axis=1) for d in [tws[p] for p in products] + list(land.values())], axis=1)
        test[name] = TrendTest(seen.all(axis=1).values)

    # ---- every combination, in both periods and in each mission on its own
    rows = []
    for name, (a, c) in windows.items():
        for p in products + ["COST-G leakage-corrected", "GFZ"]:
            for m in ["none (total storage)"] + list(land):
                for removed in (False, True):
                    x = tws[p] - (land[m] if m in land else 0) - (ice[0 if "leakage" in p else R_MAIN] if removed else 0)
                    for b in BASINS:
                        rows.append({"period": name, "grace": p, "land_model": m, "ice_removed": removed, "basin": b,
                                     **test[name].run(x[b].loc[a:c].values)})
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "trends_all_combinations.csv", index=False, float_format="%.5g")
    main_set = t1[t1["grace"].isin(products) & t1["land_model"].isin(land)]
    TW_seen = pd.concat([tws[p].notna().all(axis=1) for p in products], axis=1).all(axis=1)

    # ---- ensemble summary with all uncertainties drawn together
    models = np.array(list(land), dtype=object)

    def pick(rng):
        """The choices behind each draw: solution, land model, COST-G with or without its leakage correction, spread and size of the ice term."""
        g, m = rng.integers(0, len(products), N_DRAWS), rng.integers(0, len(land), N_DRAWS)
        r, half = rng.integers(0, len(RADII), N_DRAWS), rng.random(N_DRAWS) < 0.5
        size = rng.normal(1, GLACIER_ERROR, N_DRAWS)
        names = np.array(products, dtype=object)[g]
        corrected = (names == "COST-G") & half
        names[corrected] = "COST-G leakage-corrected"
        return names, models[m], np.where(corrected, 0, np.array(RADII)[r]), size

    rng, rng2 = np.random.default_rng(SEED), np.random.default_rng(SEED + 1)
    same = pick(rng2)                                      # both missions share their choices, so the change between them can be drawn too
    look = t1[~t1["ice_removed"]].set_index(["period", "grace", "land_model", "basin"])[["trend", "se"]]
    whole = "All five basins"
    rows, draws, parts = [], {}, {}
    for name, (a, c) in windows.items():
        years = np.arange(len(MONTHS[(MONTHS >= a) & (MONTHS <= c)])) / 12
        i, j = np.triu_indices(years.size, 1)
        ice_trend = {(r, b): float(np.median((ice[r][b].loc[a:c].values[j] - ice[r][b].loc[a:c].values[i]) / (years[j] - years[i])))
                     for r in RADII for b in BASINS}
        names, mods, radius, size = pick(rng) if name in PERIODS else same
        e = (rng if name in PERIODS else rng2).standard_normal(N_DRAWS)
        for b in BASINS:
            pair = look.loc[name].xs(b, level="basin")
            base = pair.loc[list(zip(names, mods))].values
            with_ice = base[:, 0] + e * base[:, 1]
            melt = size * np.array([ice_trend[k, b] for k in radius])
            gw = with_ice - melt
            draws[name, b] = gw
            if name in MISSIONS:                           # the same draws for the other parts of the budget
                full = pair.loc[[(k, "none (total storage)") for k in names]].values
                wet = {k: test[name].run(land[k][b].where(TW_seen).loc[a:c].values) for k in land}
                wet = np.array([(wet[k]["trend"], wet[k]["se"]) for k in mods])
                parts[name, b] = {"total storage": full[:, 0] + e * full[:, 1], "glacier ice": melt, "groundwater": gw,
                                  "soil, snow and canopy": wet[:, 0] + rng2.standard_normal(N_DRAWS) * wet[:, 1]}
            sel = main_set[(main_set["period"] == name) & (main_set["basin"] == b)]
            no_ice, inc = sel[sel["ice_removed"]], sel[~sel["ice_removed"]]
            rows.append({"period": name, "basin": b, "groundwater_mm_yr": np.median(gw), "low_90": np.quantile(gw, 0.05),
                         "high_90": np.quantile(gw, 0.95), "probability_of_decline": (gw < 0).mean(),
                         "groundwater_km3_yr": np.median(gw) * area[b] / 1e6, "km3_low_90": np.quantile(gw, 0.05) * area[b] / 1e6,
                         "km3_high_90": np.quantile(gw, 0.95) * area[b] / 1e6, "with_ice_left_in_mm_yr": np.median(with_ice),
                         "ice_term_mm_yr": ice_trend[R_MAIN, b], "significant_members": int((no_ice["p"] < 0.05).sum()),
                         "significant_with_ice_left_in": int((inc["p"] < 0.05).sum()), "members": len(no_ice),
                         "members_with_a_loss": int((no_ice["trend"] < 0).sum()),
                         "member_min": no_ice["trend"].min(), "member_max": no_ice["trend"].max(), "months_used": test[name].m,
                         **(dict(zip(("ice_share_min_pct", "ice_share_max_pct"), np.sort(100 * (1 - no_ice["trend"].values / inc["trend"].values))[[0, -1]]))
                            if name in PERIODS and ice_trend[R_MAIN, b] < -2 else {})})
        total = draws[name, whole] = sum(draws[name, b] * area[b] / 1e6 for b in BASINS)
        rows.append({"period": name, "basin": whole, "groundwater_km3_yr": np.median(total),
                     "km3_low_90": np.quantile(total, 0.05), "km3_high_90": np.quantile(total, 0.95),
                     "probability_of_decline": (total < 0).mean()})
    t2 = pd.DataFrame(rows)
    t2.to_csv(OUT / "groundwater_summary.csv", index=False, float_format="%.4g")

    # ---- did the loss of groundwater grow between the two missions?
    before, late = MISSIONS
    rows = []
    for b in BASINS + [whole]:
        x, y = draws[before, b], draws[late, b]
        rows.append({"basin": b, "unit": "km3 a year" if b == whole else "mm a year", "before_2017": np.median(x), "since_2018": np.median(y),
                     "change": np.median(y - x), "low_90": np.quantile(y - x, 0.05), "high_90": np.quantile(y - x, 0.95),
                     "probability_of_a_faster_loss": (y < x).mean()})
    t13 = pd.DataFrame(rows)
    t13.to_csv(OUT / "change_between_periods.csv", index=False, float_format="%.4g")

    # ---- mean series and table 3: one change of slope
    TW = sum(tws[p] for p in products) / len(products)
    SM = sum(land.values()) / len(land)
    GW = TW - SM - ice[R_MAIN]
    a, c = PERIODS["2002-2026"]
    rows = []
    for label, d in (("total storage", TW), ("groundwater", GW)):
        for b in BASINS:
            rows.append({"series": label, "basin": b, "member": "ensemble mean", **test["2002-2026"].one_break(d[b].loc[a:c].values)})
    for p in products:
        for m in land:
            for b in BASINS:
                rows.append({"series": "groundwater", "basin": b, "member": f"{p} - {m}",
                             **test["2002-2026"].one_break((tws[p] - land[m] - ice[R_MAIN])[b].loc[a:c].values)})
    t3 = pd.DataFrame(rows)
    t3.to_csv(OUT / "change_of_slope.csv", index=False, float_format="%.4g")

    # ---- what the total-storage trend is made of, per mission (mean series, and the 90% range of the draws)
    rows = []
    for name, (a, c) in MISSIONS.items():
        for label, d in (("total storage", TW), ("soil, snow and canopy", SM.where(TW.notna())), ("glacier ice", ice[R_MAIN].where(TW.notna())), ("groundwater", GW)):
            mid = lambda x: {"draws_median": np.median(x), "draws_low_90": np.quantile(x, 0.05), "draws_high_90": np.quantile(x, 0.95)}
            one = [{"window": name, "part": label, "basin": b, **test[name].run(d[b].loc[a:c].values), **mid(parts[name, b][label])} for b in BASINS]
            rows += one + [{"window": name, "part": label, "basin": whole + " (km3 a year)", "trend": sum(r["trend"] * area[r["basin"]] / 1e6 for r in one),
                            **mid(sum(parts[name, b][label] * area[b] / 1e6 for b in BASINS))}]
    t4 = pd.DataFrame(rows)
    t4.to_csv(OUT / "budget_by_period.csv", index=False, float_format="%.5g")

    # ---- does the answer hang on one choice?
    a, c = PERIODS["2002-2026"]
    calm = GW[BASINS[0]].loc[a:c].notna().values & ~((MONTHS >= "2016-09") & (MONTHS <= "2017-06"))
    calm_test = TrendTest(calm)
    cases = {"main ensemble mean": (GW, None), "without the noisy last GRACE months (Sep 2016 to Jun 2017)": (GW, calm_test),
             "glacier signal not spread (0 km)": (TW - SM - ice[0], None), "glacier signal spread over 300 km": (TW - SM - ice[300], None),
             "glacier ice left in": (TW - SM, None), "no change in soil or snow water": (TW - ice[R_MAIN], None)}
    cases.update({f"GRACE from {p} only": (tws[p] - SM - ice[R_MAIN], None) for p in products})
    cases["GRACE from COST-G, leakage-corrected"] = (tws["COST-G leakage-corrected"] - SM - ice[0], None)
    cases["GRACE from GFZ only"] = (tws["GFZ"] - SM - ice[R_MAIN], None)
    cases.update({f"soil and snow from {m} only": (TW - land[m] - ice[R_MAIN], None) for m in land})
    rows = []
    for label, (d, special) in cases.items():
        for b in BASINS:
            r = (special or test["2002-2026"]).run(d[b].loc[a:c].values)
            rows.append({"case": label, "basin": b, "trend_mm_yr": r["trend"], "p": r["p"]})
    t6 = pd.DataFrame(rows).pivot(index="case", columns="basin", values=["trend_mm_yr", "p"]).reindex(list(cases))
    t6.columns = [f"{b} {'trend' if k == 'trend_mm_yr' else 'p'}" for k, b in t6.columns]
    t6["Five basins km3/yr"] = sum(t6[f"{b} trend"] * area[b] / 1e6 for b in BASINS)
    t6[["Five basins km3/yr"] + [f"{b} {k}" for b in BASINS for k in ("trend", "p")]].to_csv(OUT / "sensitivity.csv", float_format="%.3g")

    # ---- since 2018 the groundwater share depends on the land model and on the GRACE solution
    a, c = MISSIONS[late]
    era5 = era5_since_2015()

    def line(y):
        r = {b: test[late].run(y[b].loc[a:c].values) for b in BASINS}
        return {**{b: r[b]["trend"] for b in BASINS}, "five_basins_km3_yr": sum(r[b]["trend"] * area[b] / 1e6 for b in BASINS),
                **{f"{b} p": r[b]["p"] for b in BASINS}}
    rows = []
    for m, d in {**land, "ERA5 (comparison only)": era5, "no change in soil or snow water": era5 * 0}.items():
        for part, y in (("soil, snow and canopy", d.where(TW.notna())), ("groundwater", TW - d - ice[R_MAIN])):
            if part == "groundwater" or not m.startswith("no change"):
                rows.append({"land_model": m, "part": part, **line(y)})
    t9 = pd.DataFrame(rows).sort_values("part", kind="stable")
    t9.to_csv(OUT / "since_2018_by_land_model.csv", index=False, float_format="%.4g")
    rows = []
    for p in products + ["COST-G leakage-corrected", "GFZ"]:
        rows += [{"grace": p, "part": "total storage", **line(tws[p].where(TW.notna()))},
                 {"grace": p, "part": "groundwater", **line((tws[p] - SM - ice[0 if "leakage" in p else R_MAIN]).where(TW.notna()))}]
    t12 = pd.DataFrame(rows).sort_values("part", kind="stable")
    t12.to_csv(OUT / "since_2018_by_grace_solution.csv", index=False, float_format="%.4g")

    # ---- false alarms of the test on series that have no trend at all
    rng, tt, rows = np.random.default_rng(99), test["2002-2026"], []
    for rho in (0.5, 0.7, 0.8, 0.9):
        eps = rng.standard_normal((1000, tt.n + 300)) * math.sqrt(1 - rho ** 2)
        y = 30 * lfilter([1.0], [1.0, -rho], eps, axis=1)[:, 300:] + 40 * np.sin(2 * np.pi * np.arange(tt.n) / 12)
        res = [tt.run(np.where(tt.obs, v, np.nan)) for v in y]
        rows.append({"persistence": rho, "calibrated_test_pct": 100 * np.mean([r["p"] < 0.05 for r in res]),
                     "plain_Mann_Kendall_pct": 100 * np.mean([r["p_plain_MK"] < 0.05 for r in res])})
    pd.DataFrame(rows).to_csv(OUT / "false_alarms_at_5pct.csv", index=False, float_format="%.3g")

    # ---- leakage across the border, and how much independent information each basin holds
    csr_trend = trend_map(*grids["CSR"])
    leakage_table(*csr_trend, grids["CSR"][4]).to_csv(OUT / "leakage_test.csv", index=False, float_format="%.3g")
    support_table({k: grids[k] for k in products}).to_csv(OUT / "spatial_support.csv", index=False, float_format="%.3g")

    # ---- independent checks, rainfall
    t5, t8 = checks(GW, area), rainfall_change()
    series = pd.concat({"total_storage": TW, "soil_snow_canopy": SM, "glacier_ice": ice[R_MAIN], "groundwater": GW}, axis=1)
    series = pd.concat([series, pd.concat({"gldas22_groundwater_comparison": gldas22}, axis=1)], axis=1)
    series.columns = [f"{x} | {y}" for x, y in series.columns]
    series.index.name = "month"
    series.to_csv(OUT / "basin_series_mm.csv", float_format="%.3f")

    # ---- figures
    style()
    members = {(p, m): tws[p] - land[m] - ice[R_MAIN] for p in products for m in land}
    save(fig_map(*csr_trend, geom, pd.read_csv(DATA / "glacier_mass_change_Gt_quarter_degree.csv")), "Figure_1")
    save(fig_series(TW, SM, ice[R_MAIN], GW, members), "Figure_2")
    save(fig_trends(main_set[main_set["period"].isin(PERIODS)], t2, products, list(land)), "Figure_3")
    save(fig_parts(t4), "Figure_4")
    a, c = PERIODS["2002-2026"]
    save(fig_break(test["2002-2026"], GW["Helmand"].loc[a:c], t3), "Figure_5")

    pd.set_option("display.width", 200)
    print("\nGroundwater trend, mm of water a year (90% range), glacier ice removed")
    for _, q in t2[t2["basin"] != "All five basins"].iterrows():
        print(f"  {q['period']}  {q['basin']:16s} {q['groundwater_mm_yr']:+5.1f}  ({q['low_90']:+.1f} to {q['high_90']:+.1f})"
              f"   significant in {int(q['significant_members'])} of {int(q['members'])} combinations")
    show = lambda t: t[t["part"] == "groundwater"][[t.columns[0]] + BASINS].round(1).to_string(index=False)
    print("\nGroundwater since June 2018, mm a year, by land model (mean of the GRACE solutions)\n" + show(t9))
    print("\nGroundwater since June 2018, mm a year, by GRACE solution (mean of the land models)\n" + show(t12))
    print("\nChange of the groundwater trend from 2002-2017 to 2018-2026\n" + t13.round(2).to_string(index=False))
    print("\nIndependent checks\n" + t5.to_string(index=False))
    print("\nRainfall change after water year 2020, per cent\n" + t8.round(0).to_string(index=False))
    print(f"\nDone in {time.time() - t0:.0f} s.")
    (OUT / "run_log.txt").write_text("".join(log.text), encoding="utf-8")

    sys.stdout = log.screen
    print(f"Tables and figures: {OUT}")


def checks(GW, area):
    """Wells and InSAR, which neither GRACE nor the land models have seen."""
    out = []
    yr = lambda p: p.year + (p.month - 0.5) / 12
    slope = lambda s: float(np.median([(v2 - v1) / (yr(p2) - yr(p1)) for k, (p1, v1) in enumerate(s.items()) for p2, v2 in list(s.items())[k + 1:]]))
    w = pd.read_csv(DATA / "kabul_wells_usgs_2004_2013.csv", dtype={"well": str})
    w["month"] = pd.PeriodIndex(w["month"], freq="M")
    lv = w.pivot_table(index="month", columns="well", values="static_depth_to_water_m")
    lv = lv[lv.columns[lv.notna().sum() >= 60]].reindex(pd.period_range("2004-08", "2013-06", freq="M"))
    pos = w.groupby("well")[["lat", "lon"]].first().loc[lv.columns]
    city = pos.index[pos["lat"].between(34.44, 34.60) & pos["lon"].between(69.02, 69.30)]
    fall = lv.apply(lambda s: slope(s.dropna()))
    out.append(["USGS wells 2004-2013, Kabul city: median fall of the water table", fall[city].median(), "m/yr", f"{len(city)} wells"])
    out.append(["USGS wells 2004-2013, outside the city: median fall", fall.drop(city).median(), "m/yr", f"{len(fall) - len(city)} wells"])
    rise = -(lv - lv.loc["2005-01":"2012-12"].mean()).median(axis=1)
    both = pd.concat([rise, GW["Kabul"].reindex(rise.index)], axis=1).dropna()
    for label, d in (("Monthly r, those wells and Kabul-basin groundwater", both),
                     ("   the same without the seasonal cycle", both - both.groupby(both.index.month).transform("mean"))):
        r = d.corr().iloc[0, 1]
        lag1 = [d.iloc[:, k].reindex(rise.index).autocorr(1) for k in (0, 1)]                     # Bretherton et al. 1999
        m = min(len(d), len(d) * (1 - lag1[0] * lag1[1]) / (1 + lag1[0] * lag1[1]))
        p = 2 * student.sf(abs(r) * math.sqrt((m - 2) / (1 - r * r)), m - 2)
        out.append([label, r, "", f"{len(d)} months, {m:.0f} of them independent, p = {p:.2f}"])
    d = pd.read_csv(DATA / "kabul_wells_ministry_total_drop.csv")
    drop = d["drop_2013_2022_m"].median()
    pts = shapely.MultiPoint(d[["lon", "lat"]].values).convex_hull
    km2 = pts.area * (111.195 ** 2) * math.cos(math.radians(d["lat"].mean()))
    out.append(["Ministry wells 2013-2022, Kabul city: median total fall", drop, "m", f"{len(d)} wells over {km2:.0f} km2"])
    for sy in (0.075, 0.15):
        out.append([f"   as water, specific yield {100 * sy:g}%", -drop * sy * km2 / area["Kabul"] * 1000 / 9, "mm/yr over the Kabul basin", ""])
    s = pd.read_csv(DATA / "insar_subsidence_by_basin.csv").set_index("basin")
    for b in BASINS:
        out.append([f"InSAR 2015-2022, {b}: land sinking 7 mm/yr or more", s.loc[b, "subsiding_area_km2_LOS_7mm"], "km2",
                    f"{s.loc[b, 'basin_observed_pct']:.0f}% of the basin observed"])
    t = pd.DataFrame(out, columns=["check", "value", "unit", "basis"])
    t.to_csv(OUT / "kabul_wells_and_insar.csv", index=False, float_format="%.4g")
    t["value"] = t["value"].map(lambda v: f"{v:.2f}")
    return t


def rainfall_change():
    """Rain and snow in water years 2021-2026 against 2002-2020, in per cent, from every record at hand.
    Very few Afghan gauges feed these records, so one of them alone would not do."""
    rain = {"CHIRPS v3": pd.read_csv(DATA / "chirps_v3_basin_rainfall_mm.csv", index_col="month")}
    o = pd.read_csv(DATA / "rainfall_gpcp_gpcc_basin_mm.csv", index_col="month")
    for name in ("GPCP v2.3", "GPCC v2022"):
        rain[name] = pd.DataFrame({b: o[f"{name}|{b}"] for b in BASINS})
    g = pd.read_csv(DATA / "afghanistan_basin_storage_gee.csv")
    for product, name in (("ERA5L", "ERA5-Land"), ("FLDAS", "FLDAS (from CHIRPS v2)")):
        rain[name] = g[g["product"] == product].pivot_table(index="month", columns="basin", values="precip_mm", aggfunc="first")
    rows = []
    for name, r in rain.items():
        year = r[BASINS].groupby([int(m[:4]) + (int(m[5:7]) >= 10) for m in r.index])
        full = year.sum()[year.count()[BASINS[0]] == 12]                   # complete water years only (October to September)
        late, early = full.loc[2021:2026], full.loc[2002:2020]
        rows.append({"record": name, "late_years": f"{late.index.min()}-{late.index.max()}", "early_years": f"{early.index.min()}-{early.index.max()}",
                     **(100 * (late.mean() / early.mean() - 1)).to_dict()})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "rainfall_change_pct.csv", index=False, float_format="%.3g")
    return t


# ------------------------------------------------------------------ figures
MINUS = "\u2212"
WIDE = 7.48                                                                # inches: the journal's full page width, 190 mm
PARTS = {"total storage": ("#1f5a99", "-"), "soil, snow and canopy": ("#c77700", "-"), "glacier ice": ("#7a7a7a", (0, (4, 1.5))), "groundwater": ("black", "-")}
SHADE = {"GSFC": "#1f5a99", "CSR": "#c77700", "JPL": "#7b3fa0", "COST-G": "#2e8b6f"}
SHAPE = {"GLDAS Noah": "o", "GLDAS VIC": "s", "GLDAS CLSM": "^", "FLDAS Noah": "D", "ERA5-Land": "v"}


def style():
    matplotlib.use("Agg")
    installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": [f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in installed], "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                         "legend.frameon": False, "savefig.dpi": 500, "savefig.bbox": "tight", "pdf.fonttype": 42, "svg.fonttype": "none"})


def save(fig, name):
    """Each figure as PDF (vector, for the journal) and as PNG."""
    for ending in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ending}")
    plt.close(fig)


def decimal_year(months):
    return np.array([p.year + (p.month - 0.5) / 12 for p in months])


def year_mean(s):
    return s.interpolate(limit=2, limit_area="inside").rolling(12, center=True, min_periods=9).mean()


def minus_ticks(ax, values, axis="x"):
    getattr(ax, f"set_{axis}ticks")(values, [str(v).replace("-", MINUS) for v in values])


def outline(ax, geom, **kw):
    for g in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom]):
        ax.plot(*g.exterior.xy, **kw)


def fig_map(lat, lon, trend, geom, ice_cells):
    """Trend of total storage, cut to the bounding box of the study area; paler outside the five basins."""
    west, east, south, north = 60.2, 75.1, 29.2, 38.7
    fig, ax = plt.subplots(figsize=(WIDE, 4.9))
    im = ax.pcolormesh(lon, lat, trend, cmap="RdBu", vmin=-30, vmax=30, shading="nearest", rasterized=True)
    country = shapely.union_all([shapely.make_valid(g) for g in geom.values()])
    outside = shapely.box(west - 1, south - 1, east + 1, north + 1).difference(country.buffer(0.01))
    for g in (outside.geoms if outside.geom_type == "MultiPolygon" else [outside]):
        ax.add_patch(PathPatch(Path2D.make_compound_path(*[Path2D(np.asarray(r.coords)) for r in [g.exterior, *g.interiors]]), fc="white", ec="none", alpha=0.62, zorder=1.5))
    for b in BASINS:
        outline(ax, geom[b], color="black", lw=0.9, zorder=2)
    wells = pd.read_csv(DATA / "dacaar_wells_first_last_level.csv")
    wells = wells[wells["used"] & wells["lat"].notna()]
    ax.plot(wells["lon"], wells["lat"], ls="", marker="o", ms=2.3, mfc="#f2c200", mec="black", mew=0.35, zorder=3)
    city = pd.read_csv(DATA / "kabul_wells_usgs_2004_2013.csv").groupby("well")[["lat", "lon"]].first()
    ax.plot(city["lon"], city["lat"], ls="", marker="s", ms=2.0, mfc="#f2c200", mec="black", mew=0.35, zorder=3)
    big = ice_cells[(ice_cells["glacier_km2"] > 20) & ice_cells["lon"].between(west, east) & ice_cells["lat"].between(south, north)]
    ax.plot(big["lon"], big["lat"], ls="", marker="^", ms=2.6, mfc="white", mec="black", mew=0.4, zorder=3)
    halo = [withStroke(linewidth=2.2, foreground="white")]
    spots = {"Kabul": (70.15, 34.75), "Panj-Amu": (69.35, 36.28), "Northern": (66.25, 35.65), "Harirud-Murghab": (64.55, 34.55), "Helmand": (64.6, 32.75)}
    for b, (x, y) in spots.items():
        ax.text(x, y, b, ha="center", va="center", fontsize=8, fontweight="bold", zorder=5, path_effects=halo)
    for name, x, y, tx, ty, side in (("Kabul city", 69.17, 34.53, 68.87, 34.47, "right"), ("Herat", 62.20, 34.35, 61.92, 33.98, "right"), ("Kandahar", 65.71, 31.61, 65.50, 31.18, "center"),
                                     ("Lashkar Gah", 64.37, 31.58, 64.22, 31.45, "right"), ("Mazar-i-Sharif", 67.11, 36.71, 67.20, 36.96, "left")):
        ax.plot(x, y, marker="*", ms=5.5, mfc="black", mec="white", mew=0.4, zorder=4)
        ax.text(tx, ty, name, ha=side, va="center", fontsize=7, zorder=5, path_effects=halo)
    ax.set(xlim=(west, east), ylim=(south, north), xlabel="Longitude (\u00b0E)", ylabel="Latitude (\u00b0N)")
    ax.set_aspect(1 / math.cos(math.radians(34)))
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02, extend="both", ticks=[-30, -15, 0, 15, 30])
    cb.ax.set_yticklabels([MINUS + "30", MINUS + "15", "0", "15", "30"])
    cb.set_label(f"Trend of total water storage, {MONTHS[0].year}\u2013{MONTHS[-1].year} (mm a\u207b\u00b9)")
    ax.legend(handles=[Line2D([], [], ls="", marker="^", ms=4, mfc="white", mec="black", mew=0.6, label="glaciers, more than 20 km\u00b2 in a 0.25\u00b0 cell"),
                       Line2D([], [], ls="", marker="o", ms=4, mfc="#f2c200", mec="black", mew=0.5, label="DACAAR wells used"),
                       Line2D([], [], ls="", marker="s", ms=3.6, mfc="#f2c200", mec="black", mew=0.5, label="USGS wells around Kabul")],
              loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, columnspacing=1.6, handletextpad=0.4)
    return fig


def fig_series(TW, SM, ICE, GW, members):
    x = decimal_year(MONTHS)
    fig, axs = plt.subplots(5, 1, figsize=(WIDE, 7.6), sharex=True, sharey=True, gridspec_kw={"hspace": 0.32})
    for k, (ax, b) in enumerate(zip(axs, BASINS)):
        ens = pd.DataFrame({m: year_mean(v[b]) for m, v in members.items()})
        ax.fill_between(x, ens.min(axis=1), ens.max(axis=1), color="#cfcfcf", lw=0)
        for (name, (col, ls)), d in zip(PARTS.items(), (TW, SM, ICE, GW)):
            y = d[b] if name == "glacier ice" else year_mean(d[b])
            ax.plot(x, y, color=col, ls=ls, lw=1.6 if name == "groundwater" else 1.1)
        ax.axhline(0, color="black", lw=0.4)
        ax.set_title(f"({'abcde'[k]}) {b}", pad=2)
    axs[0].set_xlim(2002, 2027)
    axs[0].margins(y=0.04)
    minus_ticks(axs[0], [-300, -200, -100, 0], "y")
    axs[2].set_ylabel("Storage anomaly, 12-month mean (mm of water)")
    h = [Line2D([], [], color=c, ls=ls, lw=1.6 if n == "groundwater" else 1.1, label=n) for n, (c, ls) in PARTS.items()]
    h.append(plt.Rectangle((0, 0), 1, 1, color="#cfcfcf", label="groundwater, range of all combinations"))
    axs[-1].legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, columnspacing=1.4, handletextpad=0.5)
    return fig


def fig_trends(members, summary, products, models):
    fig, axs = plt.subplots(1, 2, figsize=(WIDE, 4.9), sharey=True, sharex=True, gridspec_kw={"wspace": 0.08})
    for n_ax, (ax, name) in enumerate(zip(axs, PERIODS)):
        d = members[members["period"] == name]
        for k, b in enumerate(BASINS):
            for removed, y0 in ((False, k - 0.2), (True, k + 0.2)):
                q = d[(d["basin"] == b) & (d["ice_removed"] == removed)].reset_index(drop=True)
                for n, r in q.iterrows():
                    y = y0 + 0.13 * (n / max(len(q) - 1, 1) * 2 - 1)
                    ax.plot(r["trend"], y, marker=SHAPE[r["land_model"]], ms=4, ls="", mec=SHADE[r["grace"]], mew=0.9,
                            mfc=SHADE[r["grace"]] if r["p"] < 0.05 else "white", alpha=1 if removed else 0.45)
            s = summary[(summary["period"] == name) & (summary["basin"] == b)].iloc[0]
            ax.plot([s["low_90"], s["high_90"]], [k + 0.42] * 2, color="black", lw=1.6, solid_capstyle="butt")
            ax.plot(s["groundwater_mm_yr"], k + 0.42, marker="|", ms=8, mew=1.6, color="black")
            if k:
                ax.axhline(k - 0.46, color="#d0d0d0", lw=0.5)
        ax.axvline(0, color="black", lw=0.8)
        a, c = PERIODS[name]
        ax.set_title(f"({'ab'[n_ax]}) {pd.Period(a).strftime('%B %Y')} to {pd.Period(c).strftime('%B %Y')}")
        ax.set_xlabel("Groundwater trend (mm a\u207b\u00b9)")
    axs[0].set_yticks(range(len(BASINS)), BASINS)
    axs[0].tick_params(axis="y", labelsize=8)
    axs[0].set_ylim(len(BASINS) - 0.46, -0.46)
    lim = axs[0].get_xlim()
    axs[0].set_xlim(lim[0] - 0.2, lim[1] + 0.2)
    minus_ticks(axs[0], [v for v in range(-12, 7, 3) if lim[0] - 0.2 <= v <= lim[1] + 0.2])
    h = [Line2D([], [], ls="", marker="o", ms=5, mfc=SHADE[p], mec=SHADE[p], label=p) for p in products]
    h += [Line2D([], [], ls="", marker=SHAPE[m], ms=5, mfc="#555555", mec="#555555", label=m) for m in models]
    h += [Line2D([], [], ls="", marker="o", ms=5, mfc="#555555", mec="#555555", alpha=0.45, label="faded: ice left in"),
          Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="#555555", label="open: not significant"),
          Line2D([], [], color="black", lw=1.6, marker="|", ms=8, mew=1.6, label="median and 90% range, ice removed")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, columnspacing=1.6, handletextpad=0.4)
    return fig


def fig_parts(t4):
    fig, axs = plt.subplots(1, 2, figsize=(WIDE, 3.9), sharey=True, sharex=True, gridspec_kw={"wspace": 0.08})
    shapes = {"total storage": "o", "soil, snow and canopy": "s", "glacier ice": "^", "groundwater": "D"}
    for n_ax, (ax, name) in enumerate(zip(axs, MISSIONS)):
        for k, b in enumerate(BASINS):
            for n, (part, (col, _)) in enumerate(PARTS.items()):
                r = t4[(t4["window"] == name) & (t4["part"] == part) & (t4["basin"] == b)].iloc[0]
                y = k - 0.27 + 0.18 * n
                ax.plot([r["draws_low_90"], r["draws_high_90"]], [y, y], color=col, lw=1.2, solid_capstyle="butt")
                ax.plot(r["draws_median"], y, marker=shapes[part], ms=5, ls="", mec=col, mfc=col)
            if k:
                ax.axhline(k - 0.5, color="#d0d0d0", lw=0.5)
        ax.axvline(0, color="black", lw=0.8)
        a, c = MISSIONS[name]
        ax.set_title(f"({'ab'[n_ax]}) {name.rsplit(' ', 1)[0]}: {pd.Period(a).strftime('%B %Y')} to {pd.Period(c).strftime('%B %Y')}")
        ax.set_xlabel("Trend (mm a\u207b\u00b9)")
    axs[0].set_yticks(range(len(BASINS)), BASINS)
    axs[0].tick_params(axis="y", labelsize=8)
    axs[0].set_ylim(len(BASINS) - 0.5, -0.5)
    axs[0].margins(x=0.04)
    lim = axs[0].get_xlim()
    minus_ticks(axs[0], [v for v in range(-60, 41, 10) if lim[0] <= v <= lim[1]])
    axs[0].set_xlim(lim)
    h = [Line2D([], [], marker=shapes[p], ms=5, mfc=c, mec=c, color=c, lw=1.2, label=p) for p, (c, _) in PARTS.items()]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, columnspacing=1.6, handletextpad=0.5)
    return fig


def fig_break(test, y, t3):
    """The Helmand: groundwater without its seasonal cycle, the broken line, and the date that each combination gives."""
    mean = t3[(t3["series"] == "groundwater") & (t3["basin"] == "Helmand") & (t3["member"] == "ensemble mean")].iloc[0]
    each = t3[(t3["series"] == "groundwater") & (t3["basin"] == "Helmand") & (t3["member"] != "ensemble mean")]
    seen = np.where(test.obs)[0]
    x = test.M @ y.values.astype(float)[seen]
    when = lambda p: decimal_year([pd.Period(p, freq="M")])[0]
    t0, start = when(mean["date"]), decimal_year(MONTHS[:1])[0]
    X = np.column_stack([np.ones(seen.size), test.t, np.maximum(0, test.t - (t0 - start))])
    beta = np.linalg.lstsq(X, x, rcond=None)[0]
    fig, axs = plt.subplots(1, 2, figsize=(WIDE, 3.1), gridspec_kw={"wspace": 0.42, "width_ratios": [1.55, 1]})
    ax = axs[0]
    ax.axvspan(when(mean["date_5pct"]), when(mean["date_95pct"]), color="#ececec", lw=0)
    full = np.full(test.obs.size, np.nan)
    full[seen] = x
    ax.plot(start + np.arange(full.size) / 12, full, color="#6e6e6e", lw=0.9)
    ax.plot(start + test.t, X @ beta, color="#b3261e", lw=1.8)
    ax.axhline(0, color="black", lw=0.4)
    rate = lambda v: f"{v:.1f} mm a\u207b\u00b9".replace("-", MINUS)
    ax.text(2005.2, X[0] @ beta - 38, rate(mean["trend_before"]), color="#b3261e", fontsize=8, ha="center")
    ax.text(2021.0, np.interp(2021.0 - start, test.t, X @ beta) + 32, rate(mean["trend_after"]), color="#b3261e", fontsize=8, ha="center")
    ax.set(xlim=(2002, 2027), xlabel="Year", ylabel="Groundwater anomaly (mm of water)", title="(a) Helmand, mean of all combinations")
    ax.margins(y=0.06)
    minus_ticks(ax, [v for v in range(-150, 101, 50) if ax.get_ylim()[0] <= v <= ax.get_ylim()[1]], "y")
    ax = axs[1]
    order = list(SHAPE)
    ax.axvspan(when(mean["date_5pct"]), when(mean["date_95pct"]), color="#ececec", lw=0)
    for _, r in each.iterrows():
        g, m = r["member"].split(" - ")
        ax.plot(when(r["date"]), order.index(m) + 0.17 * (list(SHADE).index(g) - 1.5), marker=SHAPE[m], ms=5, ls="", mec=SHADE[g], mew=1.0, mfc=SHADE[g] if r["p"] < 0.05 else "white")
    for k in range(1, len(order)):
        ax.axhline(k - 0.5, color="#d0d0d0", lw=0.5)
    ax.set_yticks(range(len(order)), order)
    ax.set(ylim=(len(order) - 0.5, -0.5), xlim=(2005, 2024), xlabel="Date of the change of slope", title="(b) Date in each combination")
    h = [Line2D([], [], ls="", marker="o", ms=5, mfc=SHADE[p], mec=SHADE[p], label=p) for p in SHADE]
    h += [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="#555555", label="open: not significant"),
          plt.Rectangle((0, 0), 1, 1, color="#ececec", label="90% range of the date in (a)")]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=6, columnspacing=1.4, handletextpad=0.4)
    return fig


if __name__ == "__main__":
    main()
