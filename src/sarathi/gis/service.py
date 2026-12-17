"""Location capture, ward/zone mapping, location-based routing, nearest-facility search,
heat maps and hotspot detection.

Boundary data is loaded from GeoJSON (``data/gis/wards.geojson``) so the official PCMC GIS
ward layer can be dropped in without code changes. Pure-Python geometry (ray casting,
haversine) keeps the module dependency-free; swap in PostGIS for very large layers.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from sarathi.core.config import PROJECT_ROOT

GIS_DIR = PROJECT_ROOT / "data" / "gis"
EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def point_in_polygon(lon: float, lat: float, ring: list[list[float]]) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > lat) != (yj > lat) and lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi:
            inside = not inside
        j = i
    return inside


@dataclass
class Area:
    ward: str
    zone: str
    ward_office: str
    rings: list[list[list[float]]]
    aliases: tuple[str, ...] = ()

    def contains(self, lat: float, lon: float) -> bool:
        if not self.rings:
            return False
        outer, holes = self.rings[0], self.rings[1:]
        return point_in_polygon(lon, lat, outer) and not any(point_in_polygon(lon, lat, h) for h in holes)


@dataclass
class Facility:
    id: str
    name: str
    type: str
    lat: float
    lon: float
    address: str
    ward: str | None = None
    timings: str | None = None
    phone: str | None = None


class GISService:
    def __init__(self, gis_dir: Path = GIS_DIR):
        self.areas: list[Area] = []
        geo = json.loads((gis_dir / "wards.geojson").read_text(encoding="utf-8"))
        for feat in geo["features"]:
            props, geom = feat["properties"], feat["geometry"]
            polygons = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            for rings in polygons:
                self.areas.append(Area(props["ward"], props["zone"], props.get("ward_office", ""), rings,
                                       tuple(props.get("aliases", []))))
        with open(gis_dir / "facilities.yaml", encoding="utf-8") as fh:
            self.facilities = [Facility(**f) for f in yaml.safe_load(fh)["facilities"]]
        with open(gis_dir / "offices.yaml", encoding="utf-8") as fh:
            self.offices: dict = yaml.safe_load(fh)

    # --------------------------------------------------- mapping & routing
    def locate(self, lat: float, lon: float) -> Area | None:
        return next((a for a in self.areas if a.contains(lat, lon)), None)

    def ward_names(self) -> list[str]:
        """All recognisable place names (wards, zones, locality aliases) - used by entity extraction."""
        names = {a.ward for a in self.areas} | {a.zone for a in self.areas}
        for a in self.areas:
            names.update(a.aliases)
        return sorted(names, key=len, reverse=True)

    def area_by_name(self, name: str) -> Area | None:
        lname = name.lower()
        return next((a for a in self.areas
                     if lname in {a.ward.lower(), a.zone.lower(), *(x.lower() for x in a.aliases)}), None)

    def find_place_in_text(self, text: str) -> Area | None:
        lowered = text.lower()
        for name in self.ward_names():
            if name.lower() in lowered:
                return self.area_by_name(name)
        return None

    def route(self, lat: float | None, lon: float | None, ward_hint: str | None = None) -> dict:
        """Location-based routing: which ward/zone office owns this location."""
        area = self.locate(lat, lon) if lat is not None and lon is not None else None
        if area is None and ward_hint:
            area = self.area_by_name(ward_hint)
        if area is None:
            return {"ward": None, "zone": None, "ward_office": None, "inside_pcmc": False}
        return {"ward": area.ward, "zone": area.zone, "ward_office": area.ward_office, "inside_pcmc": True}

    def nearest_facilities(self, lat: float, lon: float, facility_type: str | None = None,
                           limit: int = 3, max_km: float = 15.0) -> list[tuple[Facility, float]]:
        pool = [f for f in self.facilities if not facility_type or f.type == facility_type]
        ranked = sorted(((f, haversine_m(lat, lon, f.lat, f.lon)) for f in pool), key=lambda t: t[1])
        return [(f, d) for f, d in ranked if d <= max_km * 1000][:limit]

    def facilities_in_ward(self, ward: str, facility_type: str | None = None) -> list[Facility]:
        return [f for f in self.facilities
                if (f.ward or "").lower() == ward.lower() and (not facility_type or f.type == facility_type)]

    # ------------------------------------------------- spatial analytics
    @staticmethod
    def heatmap(points: list[tuple[float, float]], cell_m: float = 500.0) -> list[dict]:
        """Aggregate points into a square grid (~cell_m metres) for heat-map rendering."""
        if not points:
            return []
        lat0 = sum(p[0] for p in points) / len(points)
        dlat = cell_m / 111_320.0
        dlon = cell_m / (111_320.0 * math.cos(math.radians(lat0)))
        cells = Counter((math.floor(lat / dlat), math.floor(lon / dlon)) for lat, lon in points)
        return [{"lat": round((i + 0.5) * dlat, 6), "lon": round((j + 0.5) * dlon, 6), "count": c}
                for (i, j), c in cells.most_common()]

    @classmethod
    def hotspots(cls, points: list[tuple[float, float]], cell_m: float = 500.0, z: float = 2.0) -> list[dict]:
        """Cells whose complaint density is > mean + z*std (Getis-Ord style screening)."""
        grid = cls.heatmap(points, cell_m)
        if len(grid) < 3:
            return grid[:1]
        counts = [g["count"] for g in grid]
        mean = sum(counts) / len(counts)
        std = math.sqrt(sum((c - mean) ** 2 for c in counts) / len(counts)) or 1.0
        return [{**g, "z_score": round((g["count"] - mean) / std, 2)} for g in grid if g["count"] > mean + z * std]


@lru_cache
def get_gis() -> GISService:
    return GISService()
