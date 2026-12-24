#!/usr/bin/env python3
"""Writes results/Study_area_and_wells.kmz: the five basins and every well used in the paper, for Google Earth."""
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
import afghanistan_groundwater as afg

TITLE = "Groundwater, glacier ice or dry soil? GRACE storage loss in Afghanistan's five river basins, 2002-2026"
COLOURS = {"Kabul": "a35a1f", "Panj-Amu": "0077c7", "Northern": "6f8b2e", "Harirud-Murghab": "a03f7b", "Helmand": "2a22b2"}   # KML order: blue, green, red


def point(name, lon, lat, text, style):
    return (f"<Placemark><name>{escape(name)}</name><description>{escape(text)}</description><styleUrl>#{style}</styleUrl>"
            f"<Point><coordinates>{lon:.5f},{lat:.5f},0</coordinates></Point></Placemark>")


def ring(r):
    return "<LinearRing><coordinates>" + " ".join(f"{x:.4f},{y:.4f},0" for x, y in np.asarray(r.coords)) + "</coordinates></LinearRing>"


def main():
    geom, area = afg.load_basins()
    out = [f'<?xml version="1.0" encoding="UTF-8"?>\n<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>{escape(TITLE)}</name>',
           "<description>Study area and wells. Data types: satellite gravimetry, land-surface models, glacier mass balance, water levels in wells. Time range: April 2002 to September 2026. "
           "Map lines delineate study areas and do not necessarily depict accepted national boundaries.</description>"]
    for s, icon, colour in (("dacaar", "placemark_circle", "ff00c2f2"), ("usgs", "placemark_square", "ff00c2f2"), ("ministry", "placemark_square", "ffffffff")):
        out.append(f'<Style id="{s}"><IconStyle><color>{colour}</color><scale>0.6</scale><Icon><href>http://maps.google.com/mapfiles/kml/shapes/{icon}.png</href></Icon></IconStyle>'
                   "<LabelStyle><scale>0</scale></LabelStyle></Style>")
    out.append("<Folder><name>River basins</name>")
    for b, g in geom.items():
        shape = shapely.make_valid(g).simplify(0.005)
        parts = [q for q in (shape.geoms if hasattr(shape, "geoms") else [shape]) if q.geom_type == "Polygon" and q.area > 1e-4]
        polygons = "".join(f"<Polygon><outerBoundaryIs>{ring(q.exterior)}</outerBoundaryIs></Polygon>" for q in parts)
        out.append(f"<Placemark><name>{b} basin</name><description>{area[b]:,.0f} km2 inside Afghanistan</description><Style><LineStyle><color>ff{COLOURS[b]}</color><width>2</width></LineStyle>"
                   f"<PolyStyle><color>40{COLOURS[b]}</color></PolyStyle></Style><MultiGeometry>{polygons}</MultiGeometry></Placemark>")
    out.append("</Folder>")
    w = pd.read_csv(afg.DATA / "dacaar_wells_first_last_level.csv")
    w = w[w["used"] & w["lat"].notna()]
    out.append(f"<Folder><name>DACAAR monitoring wells ({len(w)})</name>")
    out += [point(f"GWM {r.gwm_id}, {r.province}", r.lon, r.lat, f"{r.basin} basin. Depth to water {r.first_level_m:.2f} m in {r.first_year}, {r.last_level_m:.2f} m in {r.last_year}.", "dacaar") for r in w.itertuples()]
    out.append("</Folder>")
    u = pd.read_csv(afg.DATA / "kabul_wells_usgs_2004_2013.csv", dtype={"well": str}).groupby("well").agg(lat=("lat", "first"), lon=("lon", "first"), a=("month", "min"), c=("month", "max")).reset_index()
    out.append(f"<Folder><name>USGS wells around Kabul ({len(u)})</name>")
    out += [point(f"USGS well {r.well}", r.lon, r.lat, f"Kabul basin. Monthly depth to water, {r.a} to {r.c}.", "usgs") for r in u.itertuples()]
    out.append("</Folder>")
    m = pd.read_csv(afg.DATA / "kabul_wells_ministry_total_drop.csv")
    out.append(f"<Folder><name>Ministry wells in Kabul city ({len(m)})</name>")
    out += [point(f"Ministry well {r.well}", r.lon, r.lat, f"Kabul basin. Fall of the water level 2013-2022: {r.drop_2013_2022_m:.1f} m.", "ministry") for r in m.itertuples()]
    out.append("</Folder></Document></kml>")
    path = afg.OUT / "Study_area_and_wells.kmz"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("doc.kml", "\n".join(out))
    print(f"{path}: 5 basins, {len(w)} DACAAR, {len(u)} USGS and {len(m)} ministry wells")


if __name__ == "__main__":
    main()
