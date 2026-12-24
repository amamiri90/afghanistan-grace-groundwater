#!/usr/bin/env python3
"""
Wells, surface water and the other checks behind the paper
==========================================================
Run it after afghanistan_groundwater.py, without options. It takes one or two minutes and writes to the folder results:

    basins.csv                          area, alluvium, glaciers and rainfall of each basin (Table 1)
    wells_by_basin.csv                  fall of the water level in the DACAAR wells, by basin, season and start of the record
    wells_against_grace.csv             the fall that would match the GRACE-based loss, and the fall that wells show (Table 6)
    long_hydrographs.csv                when the six long DACAAR records began to fall faster
    wells_2017_to_2018.csv              fall of the water level in the printed hydrographs between the second halves of 2017 and 2018
    drop_between_the_missions.csv       storage in the first year of GRACE-FO against the last year of GRACE
    storage_by_year.csv                 total storage and groundwater per year from July to June
    change_of_slope_national.csv        does the loss of the five basins together change its slope, and when
    by_choice_before_and_after.csv      groundwater trend before 2017 and since 2018 with one choice fixed at a time
    clsm_root_zone.csv                  the Catchment model's root zone instead of its full profile
    surface_water_bounds.csv            how much reservoirs and the Hamun lakes could change the trends
    era5land_permanent_snow.csv         Panj-Amu groundwater if only the seasonal snow of ERA5-Land is counted
    summer_snow.csv                     lowest snow water of each year in every land model
    glacier_term_by_year_mm.csv         glacier term per basin and hydrological year
    other_checks.csv                    storage trend in north-east Iran, jumps in the deep soil layer of ERA5
    Figure_6, Figure_S1, Figure_S2, Graphical_abstract
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shapely
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Path2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import afghanistan_groundwater as afg

B, M, whole = afg.BASINS, afg.MONTHS, "five_basins_km3_yr"
MINUS = afg.MINUS
SPECIFIC_YIELD = (0.037, 0.15)                             # lowest and highest value used in Afghanistan: Nazari et al. (2023), Nabizada and Koylu (2026)
WITH_WELLS = ["Harirud-Murghab", "Helmand", "Northern"]


def save(table, name, **kw):
    table.to_csv(afg.OUT / name, **{"index": False, "float_format": "%.4g", **kw})
    return table


# ------------------------------------------------------------------ wells
def wells_summary():
    """First and last level of each DACAAR well, as printed in the 2023 report, for records of five years or more."""
    w = pd.read_csv(afg.DATA / "dacaar_wells_first_last_level.csv", parse_dates=["portal_first_date", "portal_last_date"])
    w = w[w["used"]].copy()
    w["rate"] = w["fall_m"] / (w["last_year"] - w["first_year"])
    years = (w["portal_last_date"] - pd.to_datetime(w["first_year"].astype(str) + "-07-01")).dt.days / 365.25
    w["fall_portal"] = w["portal_last_level_m"] - w["first_level_m"]
    w["rate_portal"] = w["fall_portal"] / years

    def line(q, fall="fall_m", rate="rate"):
        return {"wells": len(q), "falling": int((q[fall] > 0).sum()), "fell_more_than_2_m": int((q[fall] > 2).sum()), "rose_more_than_2_m": int((q[fall] < -2).sum()),
                "median_fall_m": q[fall].median(), "median_rate_m_yr": q[rate].median(), "rate_quartile_1": q[rate].quantile(0.25), "rate_quartile_3": q[rate].quantile(0.75),
                "median_years": (q["last_year"] - q["first_year"]).median()}
    rows = []
    for b in WITH_WELLS:
        q = w[w["basin"] == b]
        rows += [{"basin": b, "wells_in": "all with five years or more", **line(q)},
                 {"basin": b, "wells_in": "first reading in August to January, the half-year of the last reading", **line(q[q["portal_first_date"].dt.month.isin([8, 9, 10, 11, 12, 1])])},
                 {"basin": b, "wells_in": "last reading from the portal (January to June 2023)", **line(q[q["fall_portal"].notna()], "fall_portal", "rate_portal")},
                 {"basin": b, "wells_in": "record starts in 2005-2013", **line(q[q["first_year"] <= 2013])},
                 {"basin": b, "wells_in": "record starts in 2016-2017", **line(q[q["first_year"].between(2016, 2017)])}]
    return w, save(pd.DataFrame(rows), "wells_by_basin.csv")


def read_hydrographs():
    h = pd.read_csv(afg.DATA / "dacaar_hydrographs_read_from_report.csv", parse_dates=["date_approx"])
    h["year"] = h["date_approx"].dt.year + (h["date_approx"].dt.dayofyear - 1) / 365.25
    return h


def one_bend(x, y):
    """Best broken line with one bend: date, slope before, slope after."""
    best = None
    for t0 in np.quantile(x, np.linspace(0.1, 0.9, 161)):
        X = np.column_stack([np.ones_like(x), x, np.maximum(0, x - t0)])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        error = ((y - X @ beta) ** 2).sum()
        if best is None or error < best[0]:
            best = (error, t0, beta[1], beta[1] + beta[2])
    return best[1:]


def long_hydrographs(h):
    rows = []
    for (b, g), q in h.groupby(["basin", "gwm_id"], sort=False):
        if q["year"].max() - q["year"].min() < 10:
            continue
        x, y = q["year"].values, q["depth_to_water_m"].values
        t0, before, after = one_bend(x, y)
        rows.append({"basin": b, "gwm_id": g, "province": q["province"].iloc[0], "first": q["date_approx"].min().date(), "last": q["date_approx"].max().date(), "readings": len(q),
                     "level_first_year_m": y[x < x[0] + 1].mean(), "level_last_year_m": y[x > x[-1] - 1].mean(), "bend": f"{t0:.1f}", "fall_before_m_yr": before, "fall_after_m_yr": after})
    return save(pd.DataFrame(rows), "long_hydrographs.csv")


def from_2017_to_2018(h):
    """Mean level of July to December in 2017 and in 2018, the year in which no satellite was flying for eleven months."""
    rows = []
    for (b, province, g), q in h.groupby(["basin", "province", "gwm_id"], sort=False):
        level = {y: q.loc[q["date_approx"].between(f"{y}-07-01", f"{y}-12-31"), "depth_to_water_m"] for y in (2017, 2018)}
        rows.append({"basin": b, "province": province, "gwm_id": g, "level_2017_m": level[2017].mean(), "readings_2017": len(level[2017]), "level_2018_m": level[2018].mean(),
                     "readings_2018": len(level[2018]), "fall_m": level[2018].mean() - level[2017].mean()})
    return save(pd.DataFrame(rows).sort_values(["basin", "gwm_id"]), "wells_2017_to_2018.csv")


def drop_between_missions(TW, SM, ICE, GW, tws, land, products, area):
    """First year of GRACE-FO minus last year of GRACE, over the calendar months that both years have; and the same measure for all other pairs of years."""
    def step(d, first, second):
        a, c = d.loc[first:pd.Period(first, "M") + 11].dropna(), d.loc[second:pd.Period(second, "M") + 11].dropna()
        both = sorted(set(a.index.month) & set(c.index.month))
        change = pd.concat([c[c.index.month == m].reset_index(drop=True) - a[a.index.month == m].reset_index(drop=True) for m in both]).mean()
        return {"calendar_months": len(both), **change.to_dict(), "five_basins_km3": (change * area).sum() / 1e6}

    seen, gap = TW.notna(), ("2016-07", "2018-06")
    rows = [{"quantity": name, "years": "July 2016-June 2017 to June 2018-May 2019", **step(d.where(seen), *gap)}
            for name, d in (("total storage", TW), ("soil, snow and canopy", SM), ("glacier ice", ICE), ("groundwater", GW))]
    for m, d in land.items():
        rows += [{"quantity": f"soil, snow and canopy, {m}", "years": rows[0]["years"], **step(d.where(seen), *gap)},
                 {"quantity": f"groundwater with {m}", "years": rows[0]["years"], **step(TW - d - ICE, *gap)}]
    rows += [{"quantity": f"groundwater with GRACE from {p}", "years": rows[0]["years"], **step(tws[p] - SM - ICE, *gap)} for p in products]
    single = pd.DataFrame([step(tws[p] - d - ICE, *gap) for p in products for d in land.values()])
    for label, value in (("groundwater, combination with the largest fall", single.min()), ("groundwater, combination with the smallest fall or a rise", single.max())):
        rows.append({"quantity": label, "years": rows[0]["years"], **value.to_dict()})
    print(f"\nCombinations with a fall between the missions, of {len(single)}: {(single[B + ['five_basins_km3']] < 0).sum().to_dict()}")
    for y in [*range(2002, 2015), *range(2018, 2024)]:
        for name, d in (("total storage", TW), ("groundwater", GW)):
            rows.append({"quantity": name, "years": f"July {y}-June {y + 1} to June {y + 2}-May {y + 3}", **step(d, f"{y}-07", f"{y + 2}-06")})
    drop = save(pd.DataFrame(rows), "drop_between_the_missions.csv")
    year = np.array([m.year - (m.month < 7) for m in M])
    out = []
    for name, d in (("total storage", TW), ("groundwater", GW)):
        g = d.groupby(year)
        t = g.mean()[g.count()[B[0]] >= 7]
        t.insert(0, "quantity", name)
        t["five_basins_km3"] = (t[B] * area).sum(axis=1) / 1e6
        t.insert(1, "year", [f"July {y}-June {y + 1}" for y in t.index])
        out.append(t)
    return drop, save(pd.concat(out), "storage_by_year.csv")


def wells_against_grace(summary, by_basin):
    """The fall of the water table over a basin's alluvium that equals the GRACE-based loss, against what wells show."""
    al = pd.read_csv(afg.DATA / "alluvium_area_by_basin.csv").set_index("basin")
    s = summary[summary["period"] == "2002-2026"].set_index("basin")
    seen = by_basin[by_basin["wells_in"].str.startswith("all")].set_index("basin")
    rows = []
    for b in B:
        loss, share = -s.loc[b, "groundwater_mm_yr"], al.loc[b, "alluvium_pct"] / 100
        row = {"basin": b, "alluvium_pct": 100 * share, "grace_loss_mm_yr": loss, "loss_low": -s.loc[b, "high_90"], "loss_high": -s.loc[b, "low_90"],
               "matching_fall_high_yield_m_yr": loss / 1000 / share / SPECIFIC_YIELD[1], "matching_fall_low_yield_m_yr": loss / 1000 / share / SPECIFIC_YIELD[0]}
        if b in seen.index:
            row.update(seen.loc[b, ["wells", "falling", "median_rate_m_yr", "rate_quartile_1", "rate_quartile_3"]].to_dict())
            row["yield_that_would_match_pct"] = 100 * loss / 1000 / share / row["median_rate_m_yr"]
        rows.append(row)
    return save(pd.DataFrame(rows), "wells_against_grace.csv")


# ------------------------------------------------------------------ figures
def fig_wells(h, GW, members):
    """Top: depth to water in the DACAAR wells whose hydrographs are printed. Bottom: the GRACE-based series of the same basin."""
    fig, axs = plt.subplots(2, 3, figsize=(afg.WIDE, 4.9), sharex=True, sharey="row", gridspec_kw={"hspace": 0.2, "wspace": 0.1, "height_ratios": [1.15, 1]})
    for ax in axs.flat:
        ax.axvspan(2017.5, 2018.42, color="#f3dfc1", lw=0, zorder=0)        # July 2017 to May 2018: no satellite
    x = afg.decimal_year(M)
    dashes = {60: "-", 181: (0, (5, 1.5)), 166: (0, (1.5, 1.2)), 39: "-", 243: "-", 249: (0, (5, 1.5))}
    shade = {60: "#1f5a99", 181: "#c77700", 166: "#2e8b6f", 39: "#1f5a99", 243: "#1f5a99", 249: "#c77700"}
    for k, b in enumerate(WITH_WELLS):
        ax = axs[0, k]
        for g, q in h[h["basin"] == b].groupby("gwm_id", sort=False):
            fall = q["depth_to_water_m"] - q["depth_to_water_m"].iloc[0]
            if g in dashes:
                broken = q["year"].diff().max() > 5                         # GWM 39 was not read from mid-2007 to mid-2017
                parts = [q["year"] < 2010, q["year"] > 2010] if broken else [q["year"] > 0]
                for n, p in enumerate(parts):
                    ax.plot(q["year"][p], fall[p], color=shade[g], ls=dashes[g], lw=1.5, label=f"well {g}" if n == 0 else None, zorder=3)
                if broken:
                    ax.plot([q["year"][parts[0]].iloc[-1], q["year"][parts[1]].iloc[0]], [fall[parts[0]].iloc[-1], fall[parts[1]].iloc[0]], color=shade[g], lw=0.7, ls=(0, (1, 2)))
            else:
                ax.plot(q["year"], fall, color="#9a9a9a", lw=0.8, zorder=2)
        if k == 0:
            ax.set_ylabel("Fall of the water level\nsince the first reading (m)")
        ax.axhline(0, color="black", lw=0.4)
        ax.set_title(f"({'abc'[k]}) Wells, {b}")
        ax.plot([], [], color="#9a9a9a", lw=0.8, label="record from 2017")
        ax.legend(loc="lower left", handlelength=1.7, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.1)
        ax = axs[1, k]
        ens = pd.DataFrame({m: afg.year_mean(v[b]) for m, v in members.items()})
        ax.fill_between(x, ens.min(axis=1), ens.max(axis=1), color="#cfcfcf", lw=0)
        ax.plot(x, afg.year_mean(GW[b]), color="black", lw=1.5)
        ax.axhline(0, color="black", lw=0.4)
        ax.set_title(f"({'def'[k]}) GRACE, {b}")
        if k == 0:
            ax.set_ylabel("Groundwater anomaly,\n12-month mean (mm of water)")
    axs[0, 0].set_ylim(39, -8)
    axs[1, 0].set_xlim(2002, 2027)
    axs[1, 0].set_xticks([2005, 2010, 2015, 2020, 2025])
    afg.minus_ticks(axs[1, 0], [-100, -50, 0, 50], "y")
    fig.align_ylabels(axs[:, 0])
    return fig


def fig_kabul(GW):
    """Water level in the USGS wells against the Kabul-basin groundwater series, with and without the seasonal cycle."""
    w = pd.read_csv(afg.DATA / "kabul_wells_usgs_2004_2013.csv", dtype={"well": str})
    w["month"] = pd.PeriodIndex(w["month"], freq="M")
    lv = w.pivot_table(index="month", columns="well", values="static_depth_to_water_m")
    lv = lv[lv.columns[lv.notna().sum() >= 60]].reindex(pd.period_range("2004-08", "2013-06", freq="M"))
    rise = -(lv - lv.loc["2005-01":"2012-12"].mean()).median(axis=1)
    both = pd.concat([rise.rename("wells"), GW["Kabul"].reindex(rise.index).rename("grace")], axis=1)
    calm = both - both.groupby(both.index.month).transform("mean")
    fig, axs = plt.subplots(2, 1, figsize=(afg.WIDE, 4.4), sharex=True, gridspec_kw={"hspace": 0.28})
    x = afg.decimal_year(both.index)
    for ax, d, name in zip(axs, (both, calm), ("(a) As measured", "(b) Without the seasonal cycle")):
        z = (d - d.mean()) / d.std()
        ax.plot(x, z["grace"], color="black", lw=1.3)
        ax.plot(x, z["wells"], color="#1f5a99", lw=1.3, ls=(0, (5, 1.5)))
        ax.axhline(0, color="black", lw=0.4)
        r = d.dropna().corr().iloc[0, 1]
        ax.set_title(f"{name}, r = {r:.2f}")
        ax.set_ylabel("Standard deviations")
        afg.minus_ticks(ax, [-2, 0, 2], "y")
    fig.legend(handles=[Line2D([], [], color="black", lw=1.3, label="GRACE-based groundwater, Kabul basin"),
                        Line2D([], [], color="#1f5a99", lw=1.3, ls=(0, (5, 1.5)), label=f"water level, median of {lv.shape[1]} USGS wells")],
               loc="upper center", bbox_to_anchor=(0.5, 0.045), ncol=2)
    return fig


def fig_rain():
    """Rain and snow of each water year in five records, as a share of the 2003-2020 mean."""
    rain = {"CHIRPS v3": pd.read_csv(afg.DATA / "chirps_v3_basin_rainfall_mm.csv", index_col="month")}
    o = pd.read_csv(afg.DATA / "rainfall_gpcp_gpcc_basin_mm.csv", index_col="month")
    for name in ("GPCP v2.3", "GPCC v2022"):
        rain[name] = pd.DataFrame({b: o[f"{name}|{b}"] for b in B})
    g = pd.read_csv(afg.DATA / "afghanistan_basin_storage_gee.csv")
    for product, name in (("ERA5L", "ERA5-Land"), ("FLDAS", "FLDAS (CHIRPS v2)")):
        rain[name] = g[g["product"] == product].pivot_table(index="month", columns="basin", values="precip_mm", aggfunc="first")
    look = {"CHIRPS v3": ("#1f5a99", "o"), "GPCP v2.3": ("#c77700", "s"), "GPCC v2022": ("#2e8b6f", "^"), "ERA5-Land": ("#7b3fa0", "v"), "FLDAS (CHIRPS v2)": ("#7a7a7a", "D")}
    yearly, table = {}, []
    for name, r in rain.items():
        q = r[B].groupby([int(m[:4]) + (int(m[5:7]) >= 10) for m in r.index])
        yearly[name] = q.sum()[q.count()[B[0]] == 12].loc[2003:2026]
        table.append({"record": name, **yearly[name].mean().to_dict()})
    fig, axs = plt.subplots(5, 1, figsize=(afg.WIDE, 7.0), sharex=True, sharey=True, gridspec_kw={"hspace": 0.32})
    for k, (ax, b) in enumerate(zip(axs, B)):
        ax.axvspan(2020.5, 2026.5, color="#f0f0f0", lw=0)
        for name, y in yearly.items():
            ax.plot(y.index, 100 * y[b] / y.loc[2003:2020, b].mean(), color=look[name][0], marker=look[name][1], ms=2.8, lw=0.9, label=name)
        ax.axhline(100, color="black", lw=0.4)
        ax.set_title(f"({'abcde'[k]}) {b}", pad=2)
    axs[2].set_ylabel("Precipitation, % of the 2003\u20132020 mean")
    axs[-1].set(xlabel="Water year (October to September)", xlim=(2002.4, 2026.6))
    axs[-1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=5, columnspacing=1.3, handletextpad=0.5)
    return fig, pd.DataFrame(table)


def fig_abstract(geom, summary, budget):
    """Graphical abstract, 13 cm wide: where groundwater is lost, and what the national loss is made of."""
    fig = plt.figure(figsize=(5.12, 2.05))
    ax = fig.add_axes([0.005, 0.03, 0.46, 0.80])
    s = summary[summary["period"] == "2002-2026"].set_index("basin")["groundwater_mm_yr"]
    cmap, norm = plt.get_cmap("Reds"), plt.Normalize(0, 11)
    for b in B:
        for g in (geom[b].geoms if geom[b].geom_type == "MultiPolygon" else [geom[b]]):
            ax.add_patch(PathPatch(Path2D(np.asarray(g.exterior.coords)), fc=cmap(norm(-s[b])), ec="white", lw=0.8))
    spots = {"Kabul": (70.45, 34.55), "Panj-Amu": (69.75, 36.6), "Northern": (66.2, 36.3), "Harirud-Murghab": (64.0, 34.72), "Helmand": (64.7, 32.1)}
    for b, (x, y) in spots.items():
        ax.text(x, y, f"{b}\n{s[b]:.1f}".replace("-" + f"{abs(s[b]):.1f}", MINUS + f"{abs(s[b]):.1f}"), ha="center", va="center", fontsize=7, linespacing=1.05, color="white" if -s[b] > 6.5 else "black")
    ax.set(xlim=(60.3, 75.0), ylim=(29.3, 38.6))
    ax.set_aspect(1 / math.cos(math.radians(34)))
    ax.axis("off")
    fig.text(0.012, 0.90, "Groundwater, mm of water a year, 2002\u20132026", fontsize=7.5, fontweight="bold")
    ax = fig.add_axes([0.66, 0.24, 0.325, 0.59])
    q = budget[budget["basin"].str.startswith("All five")].set_index(["window", "part"])["draws_median"]
    names = ["total storage", "soil, snow and canopy", "glacier ice", "groundwater"]
    for n, part in enumerate(names):
        for m, (window, tint) in enumerate(zip(afg.MISSIONS, (0.45, 1.0))):
            v = q[window, part]
            y = n + (m - 0.5) * 0.36
            ax.barh(y, v, height=0.33, color=afg.PARTS[part][0], alpha=tint)
            ax.text(min(v, 0) - 0.25, y, f"{v:.1f}".replace("-", MINUS), ha="right", va="center", fontsize=7)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(range(4), ["All storage", "Soil and snow", "Glacier ice", "Groundwater"], fontsize=7)
    ax.set(xlim=(-14.8, 1.6), ylim=(3.55, -0.55))
    ax.set_xticks([])
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.text(0.985, 0.90, "All Afghanistan, km\u00b3 a year", fontsize=7.5, fontweight="bold", ha="right")
    fig.text(0.985, 0.09, "pale: 2002\u20132017    dark: 2018\u20132026", fontsize=7, ha="right")
    return fig


# ------------------------------------------------------------------ main
def main():
    geom, area = afg.load_basins()
    tws, grids = afg.load_grace(geom)
    land, _ = afg.load_land_models()
    ice, ice_year = afg.glacier_terms(geom)
    products = ["GSFC", "CSR", "JPL", "COST-G"]
    TW, SM, ICE = sum(tws[p] for p in products) / len(products), sum(land.values()) / len(land), ice[afg.R_MAIN]
    GW = TW - SM - ICE
    windows, test = {**afg.PERIODS, **afg.MISSIONS}, {}
    for name, (a, c) in windows.items():
        seen = pd.concat([d.loc[a:c].notna().all(axis=1) for d in [tws[p] for p in products] + list(land.values())], axis=1)
        test[name] = afg.TrendTest(seen.all(axis=1).values)

    def run(x, name, b):
        a, c = windows[name]
        r = test[name].run(x[b].loc[a:c].values)
        return r["trend"], r["p"]

    def line(x, name):
        r = {b: run(x, name, b) for b in B}
        return {**{b: r[b][0] for b in B}, whole: sum(r[b][0] * area[b] / 1e6 for b in B), **{f"{b} p": r[b][1] for b in B}}

    # ---- wells
    summary, budget = pd.read_csv(afg.OUT / "groundwater_summary.csv"), pd.read_csv(afg.OUT / "budget_by_period.csv")
    wells, by_basin = wells_summary()
    h = read_hydrographs()
    bends, year_2018 = long_hydrographs(h), from_2017_to_2018(h)
    match = wells_against_grace(summary, by_basin)
    members = {(p, m): tws[p] - land[m] - ICE for p in products for m in land}
    drop, by_year = drop_between_missions(TW, SM, ICE, GW, tws, land, products, area)

    # ---- one change of slope at an unknown date, for the five basins together in km3
    national = lambda d: ((d[B] * area).sum(axis=1, min_count=len(B)) / 1e6).values
    rows = [{"series": name, "member": "mean of all combinations", **test["2002-2026"].one_break(national(d))} for name, d in (("total storage", TW), ("groundwater", GW))]
    rows += [{"series": "groundwater", "member": f"{p} - {m}", **test["2002-2026"].one_break(national(d))} for (p, m), d in members.items()]
    bend = save(pd.DataFrame(rows), "change_of_slope_national.csv")
    single = bend.iloc[2:]
    print(f"Loss of the five basins faster after the change of slope: {(single['trend_after'] < single['trend_before']).sum()} of {len(single)} combinations, significant in {(single['p'] < 0.05).sum()}")

    # ---- one choice fixed at a time, before 2017 and since 2018
    cases = [("none", "mean of all combinations", GW)] + [("land model", m, TW - land[m] - ICE) for m in land]
    cases += [("GRACE solution", p, tws[p] - SM - ICE) for p in products]
    cases += [("GRACE solution", "COST-G leakage-corrected", tws["COST-G leakage-corrected"] - SM - ice[0]), ("GRACE solution", "GFZ", tws["GFZ"] - SM - ICE)]
    choice = save(pd.DataFrame([{"window": name, "fixed": fixed, "choice": c, **line(x, name)} for name in afg.MISSIONS for fixed, c, x in cases]), "by_choice_before_and_after.csv")

    # ---- the Catchment model: its profile reaches down to bedrock and so holds shallow groundwater; the root zone is the upper metre
    t = pd.read_csv(afg.DATA / "gldas_clsm_layers_basin_mm.csv", index_col="month")
    t.index = pd.PeriodIndex(t.index, freq="M")
    root = afg.anomaly(pd.DataFrame({b: t[f"rootzone|{b}"] + t[f"swe|{b}"] + t[f"canopy|{b}"] for b in B}).reindex(M))
    SM_root = (SM * len(land) - land["GLDAS CLSM"] + root) / len(land)
    rows = [{"window": name, "groundwater": label, **line(x, name)} for name in windows for label, x in
            (("CLSM, full profile", TW - land["GLDAS CLSM"] - ICE), ("CLSM, root zone", TW - root - ICE), ("mean of all combinations", GW), ("mean of all, CLSM with its root zone", TW - SM_root - ICE))]
    clsm = save(pd.DataFrame(rows), "clsm_root_zone.csv")

    # ---- surface water is still inside the groundwater term. Volumes in million m3: Salma 633 (IANS, 2016), Kajaki 1,360 in 2005 (Vining and Vecchia, 2008),
    # Dahla 288 (ADB, 2019), Naghlu 380 usable (Bazarov et al., 2023), Hamun lakes 3,809 km2 in 1999 (Modaresi Rad et al., 2022), about 1 m deep (Akbari et al., 2022)
    rows = []
    for b, label, volume, sign, opened in (("Harirud-Murghab", "Salma: empty before its opening in June 2016, full ever since", 633, 1, "2016-06"),
                                           ("Helmand", "Kajaki and Dahla: from full to empty for good, in the worst month", 1360 + 288, -1, None),
                                           ("Helmand", "Hamun lakes: the area of 1999, one metre deep, lost for good in the worst month", 3809, -1, None),
                                           ("Kabul", "Naghlu: usable volume from full to empty for good, in the worst month", 380, -1, None)):
        depth = volume / area[b] * 1000
        for name in ("2002-2026", list(afg.MISSIONS)[1]):
            months, base = pd.period_range(*windows[name], freq="M"), run(GW, name, b)[0]
            steps = [pd.Period(opened)] if opened else [months[int(f * len(months))] for f in np.arange(0.1, 0.91, 0.05)]
            change = [run(GW[[b]] - pd.DataFrame({b: np.where(M >= m, sign * depth, 0.0)}, index=M), name, b)[0] - base for m in steps]
            k = int(np.argmax(np.abs(change)))
            rows.append({"basin": b, "assumption": label, "million_m3": volume, "mm_over_the_basin": depth, "window": name, "groundwater_trend_mm_yr": base,
                         "change_if_removed_mm_yr": change[k], "month_of_the_step": str(steps[k])})
    water = save(pd.DataFrame(rows), "surface_water_bounds.csv")

    # ---- snow: only ERA5-Land keeps snow through the summer, on cells that the glacier term already covers
    g = pd.read_csv(afg.DATA / "afghanistan_basin_storage_gee.csv")
    g["month"] = pd.PeriodIndex(g["month"], freq="M")
    wide = lambda product, col: g[g["product"] == product].pivot_table(index="month", columns="basin", values=col).reindex(index=M, columns=B)
    tab = pd.read_csv(afg.DATA / "gldas_basin_components_anomaly_mm.csv", index_col="month")
    tab.index = pd.PeriodIndex(tab.index, freq="M")
    snow = {n: pd.DataFrame({b: tab[f"gldas_{k}|swe|{b}"] for b in B}).reindex(M) for k, n in (("noah", "GLDAS Noah"), ("vic", "GLDAS VIC"), ("clsm", "GLDAS CLSM"))}
    snow.update({"FLDAS Noah": wide("FLDAS", "swe_mm"), "ERA5-Land": wide("ERA5L", "swe_mm")})
    water_year = np.array([m.year + (m.month >= 10) for m in M])
    rows = []
    for n, d in snow.items():
        low = d.groupby(water_year).min().loc[2003:2026]
        for b in ("Panj-Amu", "Kabul"):
            rows.append({"land_model": n, "basin": b, "trend_of_the_summer_minimum_mm_yr": np.polyfit(low.index, low[b], 1)[0],
                         "mean_seasonal_range_mm": (d[b].groupby(water_year).max() - d[b].groupby(water_year).min()).loc[2003:2026].mean()})
    summer = save(pd.DataFrame(rows), "summer_snow.csv")
    lowest = snow["ERA5-Land"].groupby(water_year).transform("min")
    seasonal = {**land, "ERA5-Land": afg.anomaly(wide("ERA5L", "soil_mm") + snow["ERA5-Land"] - lowest + wide("ERA5L", "canopy_mm"))}
    rows, b = [], "Panj-Amu"
    for name in windows:
        for label, x, y in [(f"{p} - ERA5-Land", tws[p] - land["ERA5-Land"], tws[p] - seasonal["ERA5-Land"]) for p in products] + [("mean of all combinations", TW - SM, TW - sum(seasonal.values()) / len(seasonal))]:
            (u, pu), (v, pv) = run(x - ICE, name, b), run(y - ICE, name, b)
            rows.append({"window": name, "member": label, "as_run_mm_yr": u, "p": pu, "seasonal_snow_only_mm_yr": v, "p_seasonal": pv, "change": v - u})
    save(pd.DataFrame(rows), "era5land_permanent_snow.csv")

    # ---- glacier term per year
    t = ice_year[afg.R_MAIN][B].copy()
    t.index.name = "hydrological_year"
    t["source"] = ["WGMS" if y <= 2024 else "assumed: mean of 2015-2024" for y in t.index]
    t.to_csv(afg.OUT / "glacier_term_by_year_mm.csv", float_format="%.2f")

    # ---- north-east Iran, and the deep soil layer of ERA5
    lat, lon, trend = afg.trend_map(*grids["CSR"])
    box = np.ix_((lat > 34) & (lat < 37), (lon > 57) & (lon < 61))
    iran = np.average(trend[box], weights=np.repeat(np.cos(np.radians(lat[(lat > 34) & (lat < 37)]))[:, None], box[1].size, axis=1))
    rows = [{"check": "CSR total storage 2002-2026, north-east Iran (34-37 N, 57-61 E)", "basin": "", "value": iran, "unit": "mm a year"}]
    deep = pd.read_csv(afg.DATA / "era5_deep_soil_2002_2026_basin_mm.csv", index_col="month")
    step = deep.groupby([m[:4] for m in deep.index]).mean().diff()
    rows += [{"check": f"ERA5 soil water 1.00-2.89 m, step from {int(y) - 1} to {y}", "basin": b, "value": step.loc[y, b], "unit": "mm"} for y in ("2010", "2015") for b in B]
    save(pd.DataFrame(rows), "other_checks.csv")

    # ---- figures and the table of basins
    afg.style()
    afg.save(fig_wells(h, GW, members), "Figure_6")
    afg.save(fig_kabul(GW), "Figure_S2")
    rain, rain_mean = fig_rain()
    afg.save(rain, "Figure_S1")
    with plt.rc_context({"savefig.bbox": None, "savefig.dpi": 600}):
        afg.save(fig_abstract(geom, summary, budget), "Graphical_abstract")
    cells = pd.read_csv(afg.DATA / "glacier_mass_change_Gt_quarter_degree.csv")
    ok = {b: shapely.make_valid(geom[b]) for b in B}
    glacier = {b: sum(r["glacier_km2"] * ok[b].intersection(q).area / q.area for _, r in cells.iterrows()
                      if ok[b].intersects(q := shapely.box(r["lon"] - 0.125, r["lat"] - 0.125, r["lon"] + 0.125, r["lat"] + 0.125))) for b in B}
    al = pd.read_csv(afg.DATA / "alluvium_area_by_basin.csv").set_index("basin")
    rain_mean = rain_mean.set_index("record")
    basins = pd.DataFrame({"basin": B, "area_km2": area.values, "alluvium_pct": al.loc[B, "alluvium_pct"].values, "glacier_km2": [glacier[b] for b in B],
                           "rain_lowest_record_mm_yr": rain_mean[B].min().values, "rain_highest_record_mm_yr": rain_mean[B].max().values})
    save(basins, "basins.csv", float_format="%.1f")

    pd.set_option("display.width", 220)
    show = lambda title, t: print(f"\n{title}\n" + t.round(2).to_string(index=False))
    show("Basins", basins)
    show("DACAAR wells", by_basin)
    show("Wells against GRACE", match)
    show("Six long hydrographs", bends)
    show("Printed hydrographs, second half of 2017 to second half of 2018", year_2018)
    show("Storage, first year of GRACE-FO minus last year of GRACE, mm (total in km3), and other pairs of years", drop)
    show("Storage by year from July to June", by_year)
    show("Change of slope, five basins together, km3 a year", bend)
    show("Groundwater before 2017 and since 2018 with one choice fixed, mm a year", choice[["window", "fixed", "choice"] + B + [whole]])
    show("Catchment model: root zone instead of the full profile", clsm[["window", "groundwater"] + B + [whole]])
    show("Surface water", water)
    show("Snow left in summer", summer)
    print(f"\nTables and figures: {afg.OUT}")


if __name__ == "__main__":
    main()
