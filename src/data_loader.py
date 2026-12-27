"""Real-world DHS/UNICEF/World Bank baseline loader and large-scale CMAM cohort generator.

Fetches public subnational wasting, stunting, and maternal care baselines from the
DHS Program REST API and World Bank Open Data API (with automatic caching and offline
empirical fallback). Provides a plug-and-play parser for raw DHS Children's Recode (KR)
CSV/DTA files. Builds a verified non-overlapping 14-district / 42-clinic GeoJSON and
generates an 18,000-child (~115,000 weekly visit) longitudinal CMAM cohort paired with
code-switched English and Swahili Community Health Worker (CHW) clinical notes.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src import (
    DATA_RAW_DIR,
    RANDOM_SEED,
    SPHERE_CURE_TARGET,
    SPHERE_DEFAULT_MAX,
    ensure_directories,
)

DHS_API_URL = (
    "https://api.dhsprogram.com/rest/dhs/data"
    "?countryIds=KE,ET,MW&indicatorIds=CN_NUTS_C_WH2,CN_NUTS_C_HA2,RH_ANCP_W_SKP&f=json"
)
WB_API_URL = (
    "https://api.worldbank.org/v2/country/KEN;ETH;SOM;MWI/indicator/SH.STA.MALN.ZS"
    "?format=json&mrv=3"
)

# Embedded empirical fallback anchored on KDHS 2022, EMDHS 2019, SHDS 2020/FSNAU SMART,
# and MDHS/MICS published national/arid-zone summaries.
EMPIRICAL_FALLBACK_BASELINES: dict[str, dict[str, Any]] = {
    "Kenya": {
        "iso3": "KEN",
        "dhs_code": "KE",
        "source_survey": "KDHS 2022 (calibrated to ASAL northern counties)",
        "wasting_whz_lt_2_pct": 4.9,
        "asal_hotspot_wasting_pct": 16.4,
        "stunting_haz_lt_2_pct": 17.6,
        "underweight_pct": 10.1,
        "skilled_anc_pct": 66.0,
        "distance_barrier_pct": 29.4,
        "lean_season_peak_month": 3,
    },
    "Ethiopia": {
        "iso3": "ETH",
        "dhs_code": "ET",
        "source_survey": "EMDHS 2019 / Oromia-Somali-Afar SMART baselines",
        "wasting_whz_lt_2_pct": 7.2,
        "asal_hotspot_wasting_pct": 18.9,
        "stunting_haz_lt_2_pct": 36.8,
        "underweight_pct": 21.1,
        "skilled_anc_pct": 43.0,
        "distance_barrier_pct": 44.8,
        "lean_season_peak_month": 5,
    },
    "Somalia": {
        "iso3": "SOM",
        "dhs_code": "SO",
        "source_survey": "SHDS 2020 / FSNAU Post-Deyr & Post-Gu SMART",
        "wasting_whz_lt_2_pct": 12.1,
        "asal_hotspot_wasting_pct": 21.8,
        "stunting_haz_lt_2_pct": 27.9,
        "underweight_pct": 18.4,
        "skilled_anc_pct": 31.2,
        "distance_barrier_pct": 52.6,
        "lean_season_peak_month": 4,
    },
    "Malawi": {
        "iso3": "MWI",
        "dhs_code": "MW",
        "source_survey": "MDHS / MICS & Southern Shire Valley SMART",
        "wasting_whz_lt_2_pct": 2.6,
        "asal_hotspot_wasting_pct": 9.8,
        "stunting_haz_lt_2_pct": 35.5,
        "underweight_pct": 12.8,
        "skilled_anc_pct": 50.6,
        "distance_barrier_pct": 38.2,
        "lean_season_peak_month": 2,
    },
}


@dataclass(frozen=True)
class DistrictSpec:
    district_id: str
    district_name: str
    country: str
    region_panel: str  # "HORN" or "MALAWI"
    centroid_lon: float
    centroid_lat: float
    population_u5_k: float
    wasting_gam_pct: float
    food_insecurity_base: float
    mean_distance_km: float
    lean_amplitude: float
    polygon: tuple[tuple[float, float], ...]


# Non-overlapping rectilinear/polygonal boundaries checked by verify_non_overlapping_geojson().
# Layout preserves relative geography across Horn of Africa (11 districts) and Southern Malawi (3).
DISTRICT_SPECS: tuple[DistrictSpec, ...] = (
    # --- Ethiopia (4) ---
    DistrictSpec(
        district_id="ET-AFA",
        district_name="Afar Zone 1",
        country="Ethiopia",
        region_panel="HORN",
        centroid_lon=40.6,
        centroid_lat=11.3,
        population_u5_k=142.0,
        wasting_gam_pct=19.8,
        food_insecurity_base=0.68,
        mean_distance_km=12.4,
        lean_amplitude=0.28,
        polygon=((39.6, 10.2), (41.6, 10.2), (41.6, 12.4), (39.6, 12.4), (39.6, 10.2)),
    ),
    DistrictSpec(
        district_id="ET-BOR",
        district_name="Borena",
        country="Ethiopia",
        region_panel="HORN",
        centroid_lon=38.3,
        centroid_lat=4.7,
        population_u5_k=168.0,
        wasting_gam_pct=16.5,
        food_insecurity_base=0.61,
        mean_distance_km=11.1,
        lean_amplitude=0.24,
        polygon=((37.1, 3.8), (39.5, 3.8), (39.5, 5.6), (37.1, 5.6), (37.1, 3.8)),
    ),
    DistrictSpec(
        district_id="ET-LIB",
        district_name="Liben",
        country="Ethiopia",
        region_panel="HORN",
        centroid_lon=40.8,
        centroid_lat=4.7,
        population_u5_k=154.0,
        wasting_gam_pct=18.2,
        food_insecurity_base=0.66,
        mean_distance_km=12.9,
        lean_amplitude=0.27,
        polygon=((39.5, 3.8), (42.1, 3.8), (42.1, 5.6), (39.5, 5.6), (39.5, 3.8)),
    ),
    DistrictSpec(
        district_id="ET-DOO",
        district_name="Doolo",
        country="Ethiopia",
        region_panel="HORN",
        centroid_lon=44.6,
        centroid_lat=7.0,
        population_u5_k=118.0,
        wasting_gam_pct=20.4,
        food_insecurity_base=0.72,
        mean_distance_km=14.6,
        lean_amplitude=0.30,
        polygon=((43.2, 5.8), (46.0, 5.8), (46.0, 8.2), (43.2, 8.2), (43.2, 5.8)),
    ),
    # --- Kenya (4) ---
    DistrictSpec(
        district_id="KE-TUR",
        district_name="Turkana",
        country="Kenya",
        region_panel="HORN",
        centroid_lon=35.6,
        centroid_lat=2.9,
        population_u5_k=185.0,
        wasting_gam_pct=19.1,
        food_insecurity_base=0.67,
        mean_distance_km=12.8,
        lean_amplitude=0.26,
        polygon=((34.4, 1.5), (36.8, 1.5), (36.8, 4.3), (34.4, 4.3), (34.4, 1.5)),
    ),
    DistrictSpec(
        district_id="KE-MAR",
        district_name="Marsabit",
        country="Kenya",
        region_panel="HORN",
        centroid_lon=37.9,
        centroid_lat=2.65,
        population_u5_k=112.0,
        wasting_gam_pct=15.9,
        food_insecurity_base=0.58,
        mean_distance_km=10.8,
        lean_amplitude=0.22,
        polygon=((36.8, 1.5), (39.0, 1.5), (39.0, 3.8), (36.8, 3.8), (36.8, 1.5)),
    ),
    DistrictSpec(
        district_id="KE-WAJ",
        district_name="Wajir",
        country="Kenya",
        region_panel="HORN",
        centroid_lon=40.0,
        centroid_lat=1.9,
        population_u5_k=159.0,
        wasting_gam_pct=17.4,
        food_insecurity_base=0.62,
        mean_distance_km=11.7,
        lean_amplitude=0.25,
        polygon=((39.0, 0.5), (41.0, 0.5), (41.0, 3.3), (39.0, 3.3), (39.0, 0.5)),
    ),
    DistrictSpec(
        district_id="KE-GAR",
        district_name="Garissa",
        country="Kenya",
        region_panel="HORN",
        centroid_lon=40.0,
        centroid_lat=-0.6,
        population_u5_k=166.0,
        wasting_gam_pct=14.6,
        food_insecurity_base=0.55,
        mean_distance_km=9.6,
        lean_amplitude=0.21,
        polygon=((39.0, -1.7), (41.0, -1.7), (41.0, 0.5), (39.0, 0.5), (39.0, -1.7)),
    ),
    # --- Somalia (3) ---
    DistrictSpec(
        district_id="SO-BAK",
        district_name="Bakool (Hudur)",
        country="Somalia",
        region_panel="HORN",
        centroid_lon=43.6,
        centroid_lat=4.2,
        population_u5_k=108.0,
        wasting_gam_pct=22.4,
        food_insecurity_base=0.76,
        mean_distance_km=14.8,
        lean_amplitude=0.31,
        polygon=((42.5, 3.2), (44.7, 3.2), (44.7, 5.2), (42.5, 5.2), (42.5, 3.2)),
    ),
    DistrictSpec(
        district_id="SO-BAY",
        district_name="Bay (Baidoa)",
        country="Somalia",
        region_panel="HORN",
        centroid_lon=43.6,
        centroid_lat=2.1,
        population_u5_k=194.0,
        wasting_gam_pct=21.2,
        food_insecurity_base=0.74,
        mean_distance_km=12.6,
        lean_amplitude=0.29,
        polygon=((42.5, 1.0), (44.7, 1.0), (44.7, 3.2), (42.5, 3.2), (42.5, 1.0)),
    ),
    DistrictSpec(
        district_id="SO-MSH",
        district_name="Middle Shabelle (Jowhar)",
        country="Somalia",
        region_panel="HORN",
        centroid_lon=45.6,
        centroid_lat=2.8,
        population_u5_k=132.0,
        wasting_gam_pct=19.6,
        food_insecurity_base=0.69,
        mean_distance_km=11.4,
        lean_amplitude=0.28,
        polygon=((44.7, 1.8), (46.5, 1.8), (46.5, 3.8), (44.7, 3.8), (44.7, 1.8)),
    ),
    # --- Malawi (3) ---
    DistrictSpec(
        district_id="MW-MGC",
        district_name="Mangochi",
        country="Malawi",
        region_panel="MALAWI",
        centroid_lon=35.3,
        centroid_lat=-14.3,
        population_u5_k=178.0,
        wasting_gam_pct=8.9,
        food_insecurity_base=0.47,
        mean_distance_km=8.6,
        lean_amplitude=0.20,
        polygon=((34.6, -15.0), (36.0, -15.0), (36.0, -13.6), (34.6, -13.6), (34.6, -15.0)),
    ),
    DistrictSpec(
        district_id="MW-CKW",
        district_name="Chikwawa",
        country="Malawi",
        region_panel="MALAWI",
        centroid_lon=34.85,
        centroid_lat=-16.05,
        population_u5_k=119.0,
        wasting_gam_pct=10.4,
        food_insecurity_base=0.54,
        mean_distance_km=9.8,
        lean_amplitude=0.23,
        polygon=((34.2, -16.6), (35.5, -16.6), (35.5, -15.5), (34.2, -15.5), (34.2, -16.6)),
    ),
    DistrictSpec(
        district_id="MW-NSJ",
        district_name="Nsanje",
        country="Malawi",
        region_panel="MALAWI",
        centroid_lon=35.15,
        centroid_lat=-17.0,
        population_u5_k=82.0,
        wasting_gam_pct=11.3,
        food_insecurity_base=0.59,
        mean_distance_km=10.7,
        lean_amplitude=0.25,
        polygon=((34.7, -17.4), (35.6, -17.4), (35.6, -16.6), (34.7, -16.6), (34.7, -17.4)),
    ),
)

CLINIC_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("SC", "Stabilization Center"),
    ("OTP1", "OTP North"),
    ("OTP2", "OTP Outreach"),
)


def fetch_dhs_unicef_baselines(offline: bool = False, timeout: int = 8) -> dict[str, Any]:
    """Fetch DHS Program and World Bank nutrition baselines with caching and offline fallback."""
    ensure_directories()
    cache_path = DATA_RAW_DIR / "dhs_unicef_baselines.json"

    if offline and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached.setdefault("provenance", "cached_snapshot")
        return cached

    countries = {k: dict(v) for k, v in EMPIRICAL_FALLBACK_BASELINES.items()}
    api_records: dict[str, Any] = {"dhs_rows": 0, "world_bank_rows": 0, "errors": []}
    live_hit = False

    if not offline:
        # DHS Program REST API
        try:
            resp = requests.get(DHS_API_URL, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json().get("Data", [])
            api_records["dhs_rows"] = len(payload)
            if payload:
                live_hit = True
                code_to_country = {"KE": "Kenya", "ET": "Ethiopia", "MW": "Malawi"}
                latest: dict[tuple[str, str], tuple[int, float]] = {}
                for row in payload:
                    cc = str(row.get("CountryId", ""))
                    ind = str(row.get("IndicatorId", ""))
                    val = row.get("Value")
                    yr = int(row.get("SurveyYear", 0) or 0)
                    if cc in code_to_country and val is not None:
                        key = (cc, ind)
                        if key not in latest or yr >= latest[key][0]:
                            latest[key] = (yr, float(val))
                for (cc, ind), (yr, val) in latest.items():
                    cname = code_to_country[cc]
                    if ind == "CN_NUTS_C_WH2":
                        countries[cname]["wasting_whz_lt_2_pct"] = round(val, 1)
                        countries[cname]["dhs_latest_year"] = yr
                    elif ind == "CN_NUTS_C_HA2":
                        countries[cname]["stunting_haz_lt_2_pct"] = round(val, 1)
                    elif ind == "RH_ANCP_W_SKP":
                        countries[cname]["skilled_anc_pct"] = round(val, 1)
        except Exception as exc:  # noqa: BLE001
            api_records["errors"].append(f"DHS API fallback: {type(exc).__name__}")

        # World Bank Open Data API (UNICEF/WHO Joint Malnutrition Estimates mirror)
        try:
            resp = requests.get(WB_API_URL, timeout=timeout)
            resp.raise_for_status()
            wb_json = resp.json()
            rows = wb_json[1] if isinstance(wb_json, list) and len(wb_json) > 1 and wb_json[1] else []
            api_records["world_bank_rows"] = len(rows)
            if rows:
                live_hit = True
                iso_to_country = {"KEN": "Kenya", "ETH": "Ethiopia", "SOM": "Somalia", "MWI": "Malawi"}
                best_wb: dict[str, tuple[int, float]] = {}
                for row in rows:
                    iso = str(row.get("countryiso3code", ""))
                    val = row.get("value")
                    yr = int(row.get("date", 0) or 0)
                    if iso in iso_to_country and val is not None:
                        if iso not in best_wb or yr >= best_wb[iso][0]:
                            best_wb[iso] = (yr, float(val))
                for iso, (yr, val) in best_wb.items():
                    cname = iso_to_country[iso]
                    countries[cname]["underweight_pct"] = round(val, 1)
                    countries[cname]["wb_latest_year"] = yr
        except Exception as exc:  # noqa: BLE001
            api_records["errors"].append(f"World Bank API fallback: {type(exc).__name__}")

    provenance = "live_api" if live_hit else ("cached_snapshot" if cache_path.exists() else "offline_empirical_fallback")
    result: dict[str, Any] = {
        "provenance": provenance,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "dhs_endpoint": DHS_API_URL,
        "world_bank_endpoint": WB_API_URL,
        "api_status": api_records,
        "countries": countries,
    }
    cache_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def parse_dhs_kr_file(filepath: str | Path) -> pd.DataFrame:
    """Parse a raw DHS Children's Recode (KR) CSV or Stata (.dta) file into standardized schema.

    Handles standard DHS variable coding:
      - hw70 -> haz (divided by 100 when implied-decimal integer format is detected)
      - hw72 -> whz (divided by 100 when implied-decimal integer format is detected)
      - v024 -> region
      - v106 -> maternal_edu
      - v190 -> wealth_quintile
      - b19 / hw1 -> child_age_months
      - v467d -> distance_barrier_flag
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"DHS KR file not found: {path}")

    if path.suffix.lower() == ".dta":
        raw = pd.read_stata(path, convert_categoricals=False)
    else:
        raw = pd.read_csv(path, low_memory=False)

    raw.columns = [c.lower() for c in raw.columns]

    def _clean_z(series: pd.Series) -> pd.Series:
        vals = pd.to_numeric(series, errors="coerce")
        vals = vals.where(vals < 9990, np.nan)
        valid = vals.dropna()
        if not valid.empty and valid.abs().median() > 20:
            vals = vals / 100.0
        return vals.where(vals.between(-6.0, 6.0), np.nan)

    age_col = "b19" if "b19" in raw.columns else ("hw1" if "hw1" in raw.columns else None)
    out = pd.DataFrame(index=raw.index)
    out["haz"] = _clean_z(raw["hw70"]) if "hw70" in raw.columns else np.nan
    out["whz"] = _clean_z(raw["hw72"]) if "hw72" in raw.columns else np.nan
    out["region"] = raw["v024"] if "v024" in raw.columns else np.nan
    out["maternal_edu"] = pd.to_numeric(raw["v106"], errors="coerce") if "v106" in raw.columns else np.nan
    out["wealth_quintile"] = pd.to_numeric(raw["v190"], errors="coerce") if "v190" in raw.columns else np.nan
    out["child_age_months"] = pd.to_numeric(raw[age_col], errors="coerce") if age_col else np.nan
    if "v467d" in raw.columns:
        v467d = pd.to_numeric(raw["v467d"], errors="coerce")
        out["distance_barrier_flag"] = np.where(v467d == 1, 1, np.where(v467d.isin([0, 2]), 0, np.nan))
    else:
        out["distance_barrier_flag"] = np.nan

    out["is_wasted"] = (out["whz"] < -2.0).astype("Int64").where(out["whz"].notna(), pd.NA)
    out["is_stunted"] = (out["haz"] < -2.0).astype("Int64").where(out["haz"].notna(), pd.NA)
    out = out.dropna(subset=["whz", "haz"], how="all").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Pure-Python GeoJSON geometry helpers (zero geopandas/shapely dependency)
# ---------------------------------------------------------------------------
def _point_in_ring(px: float, py: float, ring: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(ring) - 1
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        if (y1 > py) != (y2 > py):
            x_inter = (x2 - x1) * (py - y1) / (y2 - y1 + 1e-12) + x1
            if px < x_inter:
                inside = not inside
    return inside


def _strict_bbox_overlap(
    r1: list[tuple[float, float]],
    r2: list[tuple[float, float]],
    eps: float = 1e-6,
) -> bool:
    xs1, ys1 = [p[0] for p in r1], [p[1] for p in r1]
    xs2, ys2 = [p[0] for p in r2], [p[1] for p in r2]
    ox = min(max(xs1), max(xs2)) - max(min(xs1), min(xs2))
    oy = min(max(ys1), max(ys2)) - max(min(ys1), min(ys2))
    return (ox > eps) and (oy > eps)


def build_east_africa_geojson() -> dict[str, Any]:
    """Construct verified 14-district GeoJSON for Horn of Africa and Southern Malawi."""
    features: list[dict[str, Any]] = []
    for spec in DISTRICT_SPECS:
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "district_id": spec.district_id,
                    "district_name": spec.district_name,
                    "country": spec.country,
                    "region_panel": spec.region_panel,
                    "centroid_lon": spec.centroid_lon,
                    "centroid_lat": spec.centroid_lat,
                    "population_u5_k": spec.population_u5_k,
                    "wasting_gam_pct": spec.wasting_gam_pct,
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[lon, lat] for lon, lat in spec.polygon]],
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


def verify_non_overlapping_geojson(geojson: dict[str, Any]) -> bool:
    """Verify no two district polygons have positive interior area overlap."""
    feats = geojson["features"]
    for i in range(len(feats)):
        p1 = feats[i]["properties"]
        r1 = [(c[0], c[1]) for c in feats[i]["geometry"]["coordinates"][0]]
        for j in range(i + 1, len(feats)):
            p2 = feats[j]["properties"]
            r2 = [(c[0], c[1]) for c in feats[j]["geometry"]["coordinates"][0]]
            if _strict_bbox_overlap(r1, r2):
                # Double-check interior centroid containment
                c1 = (p1["centroid_lon"], p1["centroid_lat"])
                c2 = (p2["centroid_lon"], p2["centroid_lat"])
                raise ValueError(
                    f"Overlapping district polygons detected: {p1['district_id']} vs {p2['district_id']} "
                    f"(c1_in_r2={_point_in_ring(c1[0], c1[1], r2)}, c2_in_r1={_point_in_ring(c2[0], c2[1], r1)})"
                )
    return True


# ---------------------------------------------------------------------------
# Code-switched English + Swahili CHW Clinical Note Templates
# ---------------------------------------------------------------------------
_DISTRESS_HIGH = [
    "mama amechoka sana, feels hopeless and cries after sleepless nights caring alone",
    "caregiver reports extreme exhaustion, hana nguvu tena, socially isolated from neighbors",
    "mother says stress ni kubwa mno, overwhelmed by drought losses and unable to focus",
    "mama ana huzuni kubwa, skips meals herself, expresses despair about child recovery",
]
_DISTRESS_MID = [
    "mother appears tired, anasema wasiwasi ni mingi during lean season",
    "caregiver worried about income and sleep, requests brief psychosocial check-in",
    "mild emotional strain noted, mama anajaribu but feels stretched thin at home",
]
_DISTRESS_LOW = [
    "caregiver calm and engaged, mama ana matumaini and tracks weekly clinic dates",
    "supportive grandmother accompanies mother, good morale and coping steadily",
]

_SHARING_HIGH = [
    "four younger siblings share Plumpy'Nut sachets at home, chakula hakitoshi kabisa",
    "RUTF ration depleted early because watoto wengine wanagawana sachet when maize runs out",
    "neighbor reports porridge mixed with therapeutic sachet so whole household eats",
    "severe food scarcity, mama anagawanya RUTF kwa ndugu wote before week ends",
]
_SHARING_MID = [
    "occasional sachet sharing mentioned during end of month hunger gap",
    "household food stocks low, chakula kidogo, nurse reinforced exclusive RUTF use",
]
_SHARING_LOW = [
    "exclusive RUTF feeding confirmed, empty wrappers returned intact",
    "adequate ration adherence, household received supplementary maize and oil",
]

_TRAVEL_HIGH = [
    "walked 4 hours on foot, njia imekatika na mafuriko, missed previous session",
    "transport fare too expensive, mama alipoteza kibarua cha siku to attend OTP today",
    "river crossing flooded and far distance forces mother to skip clinic visits",
    "lost daily casual wage, mwendo mrefu sana, asks for mobile outreach or voucher",
]
_TRAVEL_MID = [
    "long walk from remote village, transport cost strains weekly follow-up",
    "caregiver arrived late due to muddy road, safari ndefu from catchment border",
]
_TRAVEL_LOW = [
    "lives near OTP site, short walk and reliable attendance record",
    "received boda-boda support from neighbor, arrived on time for weighing",
]

_MISTRUST_HIGH = [
    "caregiver fears village stigma, majirani wanasema kliniki ina aibu if seen at malnutrition tent",
    "suspicious that peanut paste causes diarrhea, husband opposes returning to clinic",
    "skeptical of modern sachets, family prefers herbalist remedy, hana imani na dawa",
    "distrust after stockout last month, feels blamed by staff during weighing queue",
]
_MISTRUST_MID = [
    "uncertain why weight stalled, slight hesitation about continued RUTF dosing",
    "asked clarifying questions about side effects, modest community skepticism noted",
]
_MISTRUST_LOW = [
    "strong trust in CHW and nurses, appreciates clear MUAC color band explanation",
    "proud of child progress, encourages neighboring mothers to attend screening",
]

_AMBIGUOUS_IDIOMS = [
    "mama anasema nyumbani ni mzito sana leo, roho imelala kidogo, tutarudi siku nzuri",
    "kijiji kina maneno mengi kuhusu chakula cha mzungu, hakuna amani bado lakini anajaribu",
    "njia ina kivuli na tumbo limejaa hewa, mtoto amepunguza kulia ila kesho haijulikani",
    "familia imeweka mambo kwa Mungu, mfuko umetoboka na moyo umejaa ukungu",
    "mama alisema upepo umebadilika nyumbani, wengine wanangoja baraka kabla ya kurudi",
    "mwili wa mtoto unataka kupumzika, maneno ya wazee bado yanazunguka kichwani",
    "hakuna chakula cha kutosha ila wamesema wanasubiri mvua ya roho na nguvu",
    "shida ni kama bahari kimya leo, mama hataki kusema wazi lakini uso unaongea",
]


def _build_chw_notes(
    rng: np.random.Generator,
    distress: np.ndarray,
    sharing: np.ndarray,
    travel: np.ndarray,
    mistrust: np.ndarray,
    muac_base: np.ndarray,
) -> tuple[list[str], np.ndarray]:
    """Generate 18,000 English + Swahili code-switched CHW notes aligned to latent barriers."""
    n = len(distress)
    ambiguous_mask = rng.random(n) < 0.11
    notes: list[str] = []

    d_hi, d_md, d_lo = _DISTRESS_HIGH, _DISTRESS_MID, _DISTRESS_LOW
    s_hi, s_md, s_lo = _SHARING_HIGH, _SHARING_MID, _SHARING_LOW
    t_hi, t_md, t_lo = _TRAVEL_HIGH, _TRAVEL_MID, _TRAVEL_LOW
    m_hi, m_md, m_lo = _MISTRUST_HIGH, _MISTRUST_MID, _MISTRUST_LOW
    idioms = _AMBIGUOUS_IDIOMS

    rd = rng.integers(0, 1000, size=n)
    rs = rng.integers(0, 1000, size=n)
    rt = rng.integers(0, 1000, size=n)
    rm = rng.integers(0, 1000, size=n)
    ri = rng.integers(0, len(idioms), size=n)

    for i in range(n):
        if ambiguous_mask[i]:
            base_tag = f"MUAC {muac_base[i]:.0f}mm."
            notes.append(f"{base_tag} {idioms[ri[i]]}.")
            continue

        parts = [f"Visit intake MUAC {muac_base[i]:.0f}mm."]
        if distress[i] > 0.62:
            parts.append(d_hi[rd[i] % len(d_hi)])
        elif distress[i] > 0.38:
            parts.append(d_md[rd[i] % len(d_md)])
        else:
            parts.append(d_lo[rd[i] % len(d_lo)])

        if sharing[i] > 0.60:
            parts.append(s_hi[rs[i] % len(s_hi)])
        elif sharing[i] > 0.36:
            parts.append(s_md[rs[i] % len(s_md)])
        else:
            parts.append(s_lo[rs[i] % len(s_lo)])

        if travel[i] > 0.60:
            parts.append(t_hi[rt[i] % len(t_hi)])
        elif travel[i] > 0.36:
            parts.append(t_md[rt[i] % len(t_md)])
        else:
            parts.append(t_lo[rt[i] % len(t_lo)])

        if mistrust[i] > 0.56:
            parts.append(m_hi[rm[i] % len(m_hi)])
        elif mistrust[i] > 0.34:
            parts.append(m_md[rm[i] % len(m_md)])
        else:
            parts.append(m_lo[rm[i] % len(m_lo)])

        notes.append(" ".join(parts) + ".")

    return notes, ambiguous_mask.astype(int)


def generate_cmam_cohort(
    n_children: int = 18_000,
    baselines: dict[str, Any] | None = None,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Generate calibrated 18,000-child longitudinal CMAM cohort (~115k weekly visits)."""
    ensure_directories()
    rng = np.random.default_rng(seed)

    if baselines is None:
        baselines = fetch_dhs_unicef_baselines(offline=True)
    country_meta = baselines["countries"]

    geojson = build_east_africa_geojson()
    verify_non_overlapping_geojson(geojson)
    geojson_path = DATA_RAW_DIR / "east_africa_14_districts.geojson"
    geojson_path.write_text(json.dumps(geojson, indent=2), encoding="utf-8")

    # Build 42 clinics (3 per district: 1 SC + 2 OTP)
    clinic_rows: list[dict[str, Any]] = []
    u_true = rng.normal(0.0, 0.42, size=len(DISTRICT_SPECS) * len(CLINIC_SUFFIXES))
    u_true = u_true - u_true.mean()  # zero-center latent frailty
    c_idx = 0
    for d_spec in DISTRICT_SPECS:
        for suf_code, suf_name in CLINIC_SUFFIXES:
            is_sc = 1 if suf_code == "SC" else 0
            stockout_rate = float(np.clip(0.07 + 0.08 * d_spec.food_insecurity_base + rng.normal(0, 0.03), 0.02, 0.28))
            staffing_ratio = float(np.clip(1.0 - 0.35 * max(u_true[c_idx], -0.4) + rng.normal(0, 0.08), 0.55, 1.35))
            clinic_rows.append(
                {
                    "clinic_idx": c_idx,
                    "clinic_id": f"{d_spec.district_id}-{suf_code}",
                    "clinic_name": f"{d_spec.district_name} {suf_name}",
                    "clinic_type": "SC" if is_sc else "OTP",
                    "district_id": d_spec.district_id,
                    "district_name": d_spec.district_name,
                    "country": d_spec.country,
                    "region_panel": d_spec.region_panel,
                    "wasting_gam_pct": d_spec.wasting_gam_pct,
                    "mean_distance_km": round(d_spec.mean_distance_km + (1.8 if is_sc else -0.5), 2),
                    "stockout_rate": round(stockout_rate, 3),
                    "staffing_ratio": round(staffing_ratio, 3),
                    "true_log_frailty": round(float(u_true[c_idx]), 4),
                    "true_frailty_mult": round(float(math.exp(u_true[c_idx])), 4),
                }
            )
            c_idx += 1
    clinics_df = pd.DataFrame(clinic_rows)

    # Seasonal wasting surveillance series (24 months per district)
    month_dates = pd.date_range("2024-01-01", periods=24, freq="MS")
    seasonal_rows: list[dict[str, Any]] = []
    for d_spec in DISTRICT_SPECS:
        peak_m = int(country_meta[d_spec.country]["lean_season_peak_month"])
        for t_m, dt in enumerate(month_dates):
            phase = 2.0 * math.pi * (dt.month - peak_m) / 12.0
            wave = 0.5 * (1.0 + math.cos(phase))
            gam = d_spec.wasting_gam_pct * (0.82 + 0.36 * wave * (d_spec.lean_amplitude / 0.25)) + rng.normal(0, 0.45)
            rain_anom = -1.2 * wave + rng.normal(0, 0.45)
            seasonal_rows.append(
                {
                    "district_id": d_spec.district_id,
                    "country": d_spec.country,
                    "month": dt.strftime("%Y-%m"),
                    "gam_prevalence_pct": round(float(max(3.5, gam)), 2),
                    "rainfall_anomaly_z": round(float(rain_anom), 2),
                }
            )
    seasonal_df = pd.DataFrame(seasonal_rows)

    # Assign 18,000 children proportional to district wasting * population_u5_k
    d_weights = np.array([d.population_u5_k * d.wasting_gam_pct for d in DISTRICT_SPECS], dtype=float)
    d_weights /= d_weights.sum()
    dist_idx = rng.choice(len(DISTRICT_SPECS), size=n_children, p=d_weights)
    clinic_offset = rng.choice([0, 1, 2], size=n_children, p=[0.24, 0.40, 0.36])
    clinic_idx_arr = dist_idx * 3 + clinic_offset

    # Vectorized child & household covariates
    d_fi = np.array([d.food_insecurity_base for d in DISTRICT_SPECS])[dist_idx]
    d_dist = np.array([d.mean_distance_km for d in DISTRICT_SPECS])[dist_idx]
    d_amp = np.array([d.lean_amplitude for d in DISTRICT_SPECS])[dist_idx]
    d_country = np.array([d.country for d in DISTRICT_SPECS])[dist_idx]
    d_id = np.array([d.district_id for d in DISTRICT_SPECS])[dist_idx]
    d_name = np.array([d.district_name for d in DISTRICT_SPECS])[dist_idx]
    d_panel = np.array([d.region_panel for d in DISTRICT_SPECS])[dist_idx]

    c_id_arr = clinics_df["clinic_id"].to_numpy()[clinic_idx_arr]
    c_u = clinics_df["true_log_frailty"].to_numpy()[clinic_idx_arr]
    c_stock = clinics_df["stockout_rate"].to_numpy()[clinic_idx_arr]
    c_type = clinics_df["clinic_type"].to_numpy()[clinic_idx_arr]

    age_months = np.clip(rng.gamma(shape=3.1, scale=7.2, size=n_children), 6.0, 59.0).round(1)
    female = rng.binomial(1, 0.49, size=n_children)
    maternal_age = np.clip(rng.normal(26.5, 6.2, size=n_children), 16.0, 46.0).round(0).astype(int)
    maternal_edu_yrs = np.clip(rng.poisson(3.2, size=n_children), 0, 14)
    siblings_u5 = np.clip(rng.poisson(1.8 + 0.8 * d_fi), 0, 6)
    household_size = np.clip(siblings_u5 + rng.integers(2, 6, size=n_children), 3, 12)
    food_insecurity = np.clip(rng.normal(d_fi, 0.16), 0.05, 0.99)
    lean_season_shock = np.clip(rng.normal(0.45 + d_amp * 0.8, 0.25), 0.0, 1.0)
    enroll_month = rng.integers(1, 13, size=n_children)
    rainfall_base = -0.8 * lean_season_shock + rng.normal(0.0, 0.55, size=n_children)

    travel_distance_km = np.clip(rng.lognormal(mean=np.log(np.maximum(d_dist, 2.0)) - 0.18, sigma=0.58), 0.6, 36.0)
    far_clinic = (travel_distance_km > 10.0).astype(int)
    is_sam = (rng.random(n_children) < np.clip(0.38 + 0.22 * d_fi, 0.25, 0.72)).astype(int)
    edema_baseline = np.where(is_sam == 1, rng.binomial(1, 0.11, size=n_children), 0)

    muac_baseline = np.where(
        is_sam == 1,
        np.clip(rng.normal(109.5, 4.2, size=n_children), 93.0, 114.9),
        np.clip(rng.normal(120.2, 2.9, size=n_children), 115.0, 124.9),
    )
    whz_baseline = np.where(
        is_sam == 1,
        np.clip(rng.normal(-3.35, 0.48, size=n_children), -5.2, -2.5),
        np.clip(rng.normal(-2.45, 0.34, size=n_children), -3.2, -1.7),
    )

    # Behavioral latent drivers (explicit causal mediation: far_clinic -> distress -> default)
    true_maternal_distress = np.clip(
        0.16
        + 0.30 * far_clinic
        + 0.26 * food_insecurity
        + 0.14 * lean_season_shock
        + 0.03 * np.maximum(siblings_u5 - 1, 0)
        - 0.014 * maternal_edu_yrs
        + rng.normal(0.0, 0.11, size=n_children),
        0.02,
        0.98,
    )
    true_rutf_sharing = np.clip(
        0.12
        + 0.11 * siblings_u5
        + 0.38 * food_insecurity
        + 0.10 * lean_season_shock
        + rng.normal(0.0, 0.10, size=n_children),
        0.02,
        0.98,
    )
    true_travel_fatigue = np.clip(
        0.14
        + 0.32 * far_clinic
        + 0.015 * np.minimum(travel_distance_km, 25.0)
        + 0.10 * lean_season_shock
        + rng.normal(0.0, 0.10, size=n_children),
        0.02,
        0.98,
    )
    true_treatment_mistrust = np.clip(
        0.16
        + 0.22 * (1.0 - np.clip(maternal_edu_yrs / 10.0, 0, 1))
        + 0.50 * c_stock
        + 0.18 * np.maximum(c_u, -0.3)
        + rng.normal(0.0, 0.12, size=n_children),
        0.02,
        0.98,
    )

    # Competing-risks hazard linear predictors (strong clinic shared frailty ICC ~8-12%)
    logit_default = (
        -2.78
        + 0.44 * far_clinic
        + 2.35 * (true_maternal_distress - 0.45)
        + 0.95 * (true_travel_fatigue - 0.45)
        + 0.85 * (true_treatment_mistrust - 0.38)
        + 1.05 * c_u
        + 0.38 * (is_sam - 0.5)
        + 0.42 * (lean_season_shock - 0.5)
        + 0.28 * (food_insecurity - 0.6)
    )
    p_default = 1.0 / (1.0 + np.exp(-logit_default))

    logit_relapse = (
        -2.65
        + 2.05 * (true_rutf_sharing - 0.45)
        + 1.05 * (food_insecurity - 0.58)
        + 0.78 * (true_maternal_distress - 0.45)
        + 0.85 * c_u
        + 0.52 * (lean_season_shock - 0.5)
        + 0.38 * is_sam
        + 0.24 * edema_baseline
    )
    p_relapse_cond = 1.0 / (1.0 + np.exp(-logit_relapse))

    # Draw competing outcomes: 0=Sustained Recovery, 1=Default/Dropout, 2=Post-Discharge Relapse
    is_default = rng.random(n_children) < p_default
    is_relapse = (~is_default) & (rng.random(n_children) < p_relapse_cond)
    event_type = np.where(is_default, 1, np.where(is_relapse, 2, 0)).astype(int)

    # Event week / censoring times (1..16)
    # Defaulters exit earlier when distress, travel fatigue, or frailty are high
    def_lambda = np.clip(0.14 + 0.24 * true_maternal_distress + 0.18 * true_travel_fatigue + 0.08 * np.maximum(c_u, 0), 0.10, 0.55)
    t_default = np.clip(np.round(1.0 + rng.exponential(scale=1.0 / def_lambda, size=n_children)), 2, 12).astype(int)
    # Continuous time-to-default proxy for conformal regression (default week for defaulters;
    # projected latent dropout horizon for retained children so every child has a meaningful time-risk estimate).
    latent_nondefault_t = np.clip(
        np.round(9.8 + 3.2 * (1.0 - true_maternal_distress) + 2.4 * (1.0 - true_travel_fatigue) - 1.5 * c_u + rng.normal(0, 1.35, size=n_children)),
        7,
        16,
    ).astype(int)
    time_to_default_weeks = np.where(
        event_type == 1,
        t_default + rng.normal(0.0, 0.22, size=n_children),
        latent_nondefault_t + rng.normal(0.0, 0.35, size=n_children),
    )
    time_to_default_weeks = np.clip(time_to_default_weeks, 1.2, 16.0).round(2)

    t_relapse = np.clip(rng.integers(5, 13, size=n_children), 4, 12)
    t_recover = np.clip(np.round(rng.normal(7.2 + 1.5 * is_sam, 1.35, size=n_children)), 4, 10).astype(int)
    event_week = np.where(event_type == 1, t_default, np.where(event_type == 2, t_relapse, t_recover)).astype(int)

    # Number of observed longitudinal weekly visits (mean ~6.4 -> ~115,000 total visits)
    n_visits = np.where(
        event_type == 1,
        np.clip(t_default + rng.integers(-1, 1, size=n_children), 2, 12),
        np.where(
            event_type == 2,
            np.clip(t_relapse + rng.integers(0, 1, size=n_children), 3, 12),
            np.clip(rng.integers(5, 9, size=n_children), 4, 10),
        ),
    ).astype(int)

    # Build vectorized longitudinal visits table (~115k rows)
    child_ids_rep = np.repeat(np.arange(n_children, dtype=np.int32), n_visits)
    total_visits = len(child_ids_rep)
    # visit_week = 1..n_visits_i
    offsets = np.concatenate([[0], np.cumsum(n_visits[:-1])])
    visit_week = (np.arange(total_visits) - np.repeat(offsets, n_visits) + 1).astype(np.int16)

    ev_rep = event_type[child_ids_rep]
    muac0_rep = muac_baseline[child_ids_rep]
    whz0_rep = whz_baseline[child_ids_rep]
    share_rep = true_rutf_sharing[child_ids_rep]
    dist_rep = true_maternal_distress[child_ids_rep]
    trav_rep = true_travel_fatigue[child_ids_rep]
    mist_rep = true_treatment_mistrust[child_ids_rep]
    edema0_rep = edema_baseline[child_ids_rep]
    rain0_rep = rainfall_base[child_ids_rep]
    stock_rep = c_stock[child_ids_rep]
    n_vis_rep = n_visits[child_ids_rep]
    frac = (visit_week - 1) / np.maximum(n_vis_rep - 1, 1)

    # MUAC weekly velocity depends on RUTF sharing, maternal distress, and natural variation
    base_gain = np.where(
        ev_rep == 0,
        2.15 - 0.75 * share_rep - 0.25 * dist_rep,
        np.where(ev_rep == 1, 1.35 - 0.70 * share_rep - 0.35 * dist_rep, 1.55 - 0.85 * share_rep),
    )
    # Subtle late-stage trajectories (post-landmark only to preserve realistic forecasting)
    relapse_dip = np.where((ev_rep == 2) & (visit_week >= 5), -1.8 * (visit_week - 4) * 0.45, 0.0)
    default_stall = np.where((ev_rep == 1) & (visit_week >= 5), -0.95, 0.0)

    muac_mm = muac0_rep + base_gain * (visit_week - 1) + relapse_dip + default_stall + rng.normal(0, 1.65, size=total_visits)
    muac_mm = np.clip(muac_mm, 88.0, 146.0)
    # Exact delta_muac within child
    prev_muac = np.roll(muac_mm, 1)
    is_first = visit_week == 1
    delta_muac = np.where(is_first, 0.0, muac_mm - prev_muac)

    whz = whz0_rep + 0.16 * (muac_mm - muac0_rep) / 2.2 + rng.normal(0, 0.16, size=total_visits)
    whz = np.clip(whz, -5.5, 0.5)

    p_edema = np.where(
        edema0_rep == 1,
        np.clip(0.85 * np.exp(-0.55 * (visit_week - 1)) + np.where(ev_rep == 2, 0.18 * frac, 0.0), 0.02, 0.95),
        np.where(ev_rep == 2, 0.05 * frac, 0.01),
    )
    edema_flag = rng.binomial(1, p_edema).astype(np.int8)

    p_miss = np.clip(
        0.05
        + 0.20 * trav_rep
        + 0.16 * dist_rep
        + 0.14 * mist_rep
        + np.where((ev_rep == 1) & (visit_week >= 5), 0.28, 0.0)
        + np.where((ev_rep == 2) & (visit_week >= 6), 0.12, 0.0),
        0.01,
        0.85,
    )
    missed_raw = rng.binomial(1, p_miss).astype(np.int8)
    missed_raw[is_first] = 0
    # Compute cumulative missed streak within child in pure vectorized pass
    miss_streak = np.zeros(total_visits, dtype=np.int8)
    cur = np.zeros(n_children, dtype=np.int8)
    max_w = int(visit_week.max())
    for w in range(1, max_w + 1):
        m = visit_week == w
        cid_w = child_ids_rep[m]
        mr_w = missed_raw[m]
        cur[cid_w] = np.where(mr_w == 1, cur[cid_w] + 1, 0)
        miss_streak[m] = cur[cid_w]

    rainfall_anomaly = np.clip(rain0_rep + rng.normal(0.0, 0.32, size=total_visits), -3.0, 3.0)
    rutf_stockout_week = rng.binomial(1, np.clip(stock_rep * (1.0 + 0.3 * np.maximum(ev_rep == 1, 0)), 0.01, 0.45)).astype(np.int8)

    visits_df = pd.DataFrame(
        {
            "child_idx": child_ids_rep,
            "visit_week": visit_week,
            "muac_mm": np.round(muac_mm, 1).astype(np.float32),
            "whz": np.round(whz, 2).astype(np.float32),
            "delta_muac": np.round(delta_muac, 2).astype(np.float32),
            "edema_flag": edema_flag,
            "missed_visit_streak": miss_streak,
            "rainfall_anomaly": np.round(rainfall_anomaly, 2).astype(np.float32),
            "rutf_stockout_week": rutf_stockout_week,
        }
    )

    notes, is_ambiguous = _build_chw_notes(
        rng=rng,
        distress=true_maternal_distress,
        sharing=true_rutf_sharing,
        travel=true_travel_fatigue,
        mistrust=true_treatment_mistrust,
        muac_base=muac_baseline,
    )

    # Recurrent relapse episode flag for shared-frailty survival table
    children_df = pd.DataFrame(
        {
            "child_idx": np.arange(n_children, dtype=np.int32),
            "child_id": [f"CMAM-{i:05d}" for i in range(n_children)],
            "clinic_idx": clinic_idx_arr.astype(np.int16),
            "clinic_id": c_id_arr,
            "clinic_type": c_type,
            "district_id": d_id,
            "district_name": d_name,
            "country": d_country,
            "region_panel": d_panel,
            "age_months": age_months.astype(np.float32),
            "female": female.astype(np.int8),
            "maternal_age": maternal_age.astype(np.int16),
            "maternal_edu_yrs": maternal_edu_yrs.astype(np.int8),
            "siblings_u5": siblings_u5.astype(np.int8),
            "household_size": household_size.astype(np.int8),
            "food_insecurity": np.round(food_insecurity, 4).astype(np.float32),
            "lean_season_shock": np.round(lean_season_shock, 4).astype(np.float32),
            "enroll_month": enroll_month.astype(np.int8),
            "travel_distance_km": np.round(travel_distance_km, 2).astype(np.float32),
            "far_clinic": far_clinic.astype(np.int8),
            "is_sam": is_sam.astype(np.int8),
            "edema_baseline": edema_baseline.astype(np.int8),
            "muac_baseline": np.round(muac_baseline, 1).astype(np.float32),
            "whz_baseline": np.round(whz_baseline, 2).astype(np.float32),
            "n_visits": n_visits.astype(np.int16),
            "event_type": event_type.astype(np.int8),
            "default_dropout": (event_type == 1).astype(np.int8),
            "post_discharge_relapse": (event_type == 2).astype(np.int8),
            "sustained_recovery": (event_type == 0).astype(np.int8),
            "event_week": event_week.astype(np.int16),
            "time_to_default_weeks": time_to_default_weeks.astype(np.float32),
            "true_maternal_distress": np.round(true_maternal_distress, 4).astype(np.float32),
            "true_rutf_sharing": np.round(true_rutf_sharing, 4).astype(np.float32),
            "true_travel_fatigue": np.round(true_travel_fatigue, 4).astype(np.float32),
            "true_treatment_mistrust": np.round(true_treatment_mistrust, 4).astype(np.float32),
            "is_ambiguous_idiom": is_ambiguous.astype(np.int8),
            "chw_note": notes,
        }
    )

    # Compute observed clinic-level cure/default/relapse rates and Sphere status
    c_stats = (
        children_df.groupby("clinic_idx")
        .agg(
            enrolled=("child_idx", "count"),
            cure_rate=("sustained_recovery", "mean"),
            default_rate=("default_dropout", "mean"),
            relapse_rate=("post_discharge_relapse", "mean"),
            far_clinic_share=("far_clinic", "mean"),
            mean_food_insecurity=("food_insecurity", "mean"),
        )
        .reset_index()
    )
    clinics_df = clinics_df.merge(c_stats, on="clinic_idx", how="left")
    clinics_df["sphere_compliant"] = (
        (clinics_df["cure_rate"] >= SPHERE_CURE_TARGET)
        & (clinics_df["default_rate"] <= SPHERE_DEFAULT_MAX)
    ).astype(int)

    # Persist raw files
    children_df.to_csv(DATA_RAW_DIR / "cmam_children.csv.gz", index=False, compression="gzip")
    visits_df.to_csv(DATA_RAW_DIR / "cmam_visits.csv.gz", index=False, compression="gzip")
    clinics_df.to_csv(DATA_RAW_DIR / "cmam_clinics.csv", index=False)
    seasonal_df.to_csv(DATA_RAW_DIR / "cmam_seasonal_wasting.csv", index=False)

    return children_df, visits_df, clinics_df, seasonal_df, geojson


def load_raw_cmam_data(offline: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load cached CMAM dataset or generate it if absent."""
    ensure_directories()
    baselines = fetch_dhs_unicef_baselines(offline=offline)
    children_path = DATA_RAW_DIR / "cmam_children.csv.gz"
    visits_path = DATA_RAW_DIR / "cmam_visits.csv.gz"
    clinics_path = DATA_RAW_DIR / "cmam_clinics.csv"
    seasonal_path = DATA_RAW_DIR / "cmam_seasonal_wasting.csv"
    geojson_path = DATA_RAW_DIR / "east_africa_14_districts.geojson"

    if all(p.exists() for p in (children_path, visits_path, clinics_path, seasonal_path, geojson_path)):
        children_df = pd.read_csv(children_path)
        visits_df = pd.read_csv(visits_path)
        clinics_df = pd.read_csv(clinics_path)
        seasonal_df = pd.read_csv(seasonal_path)
        geojson = json.loads(geojson_path.read_text(encoding="utf-8"))
        return children_df, visits_df, clinics_df, seasonal_df, geojson, baselines

    children_df, visits_df, clinics_df, seasonal_df, geojson = generate_cmam_cohort(baselines=baselines)
    return children_df, visits_df, clinics_df, seasonal_df, geojson, baselines
