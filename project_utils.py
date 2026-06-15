from pathlib import Path

import numpy as np
import pandas as pd


DOWNLOADS = Path.home() / "Downloads"
PC_TO_LY = 3.26156
PC_TO_KM = 3.085677581e13
VOYAGER_KMH = 61000
HOURS_PER_YEAR = 8766


def find_file(pattern: str) -> Path:
    matches = sorted(DOWNLOADS.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file found in Downloads matching {pattern!r}")
    return matches[0]


def read_nasa_csv(path: Path) -> pd.DataFrame:
    # NASA archive CSV files include metadata rows beginning with '#'.
    return pd.read_csv(path, comment="#", low_memory=False)


def minmax_score(series: pd.Series, log: bool = False, invert: bool = False) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if log:
        values = np.log10(values.clip(lower=0) + 1)
    lo, hi = values.min(), values.max()
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        score = pd.Series(0.5, index=series.index)
    else:
        score = (values - lo) / (hi - lo)
    if invert:
        score = 1 - score
    return score.clip(0, 1).fillna(0)


def star_type_from_temp(temp):
    if pd.isna(temp):
        return "Unknown"
    if temp < 3700:
        return "M-type"
    if temp < 5200:
        return "K-type"
    if temp < 6000:
        return "G-type"
    if temp < 7500:
        return "F-type"
    if temp < 10000:
        return "A-type"
    return "Hot star"


def load_and_prepare(raw_path: Path | None = None, td_path: Path | None = None) -> pd.DataFrame:
    raw_path = raw_path or find_file("raw*.csv")
    td_path = td_path or find_file("TD_*.csv")

    raw = read_nasa_csv(raw_path)
    td = read_nasa_csv(td_path)

    raw_cols = [
        "pl_name",
        "hostname",
        "sy_snum",
        "sy_pnum",
        "discoverymethod",
        "disc_year",
        "disc_facility",
        "pl_controv_flag",
        "pl_orbper",
        "pl_orbsmax",
        "pl_rade",
        "pl_bmasse",
        "pl_bmassprov",
        "pl_orbeccen",
        "pl_insol",
        "pl_eqt",
        "st_spectype",
        "st_teff",
        "st_rad",
        "st_mass",
        "st_met",
        "st_logg",
        "ra",
        "dec",
        "sy_dist",
        "sy_vmag",
        "sy_kmag",
        "sy_gaiamag",
    ]
    td_cols = [
        "pl_name",
        "default_flag",
        "pl_trandep",
        "pl_trandur",
        "pl_ratror",
        "pl_ratdor",
        "pl_imppar",
        "pl_orbincl",
        "ttv_flag",
        "sy_tmag",
    ]

    raw = raw[[c for c in raw_cols if c in raw.columns]].drop_duplicates("pl_name")
    td = td[[c for c in td_cols if c in td.columns]]
    td["default_flag"] = pd.to_numeric(td["default_flag"], errors="coerce")
    td = td[td["default_flag"] == 1].drop_duplicates("pl_name")

    df = raw.merge(td, on="pl_name", how="inner")

    numeric_cols = [
        "disc_year",
        "sy_snum",
        "sy_pnum",
        "pl_orbper",
        "pl_orbsmax",
        "pl_rade",
        "pl_bmasse",
        "pl_orbeccen",
        "pl_insol",
        "pl_eqt",
        "st_teff",
        "st_rad",
        "st_mass",
        "st_met",
        "st_logg",
        "ra",
        "dec",
        "sy_dist",
        "sy_vmag",
        "sy_kmag",
        "sy_gaiamag",
        "pl_trandep",
        "pl_trandur",
        "pl_ratror",
        "pl_ratdor",
        "pl_imppar",
        "pl_orbincl",
        "ttv_flag",
        "sy_tmag",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["distance_ly"] = df["sy_dist"] * PC_TO_LY
    df["reply_years"] = df["distance_ly"] * 2
    df["voyager_years"] = df["sy_dist"] * PC_TO_KM / VOYAGER_KMH / HOURS_PER_YEAR
    df["star_type"] = df["st_teff"].apply(star_type_from_temp)

    df["temp_score"] = (1 - (df["pl_eqt"] - 288).abs() / 220).clip(0, 1).fillna(0)
    df["radius_score"] = (1 - (df["pl_rade"] - 1).abs() / 2).clip(0, 1).fillna(0)
    df["mass_score"] = (1 - np.log10(df["pl_bmasse"].clip(lower=0.1)).abs() / 2).clip(0, 1).fillna(0)
    df["distance_score"] = minmax_score(df["distance_ly"], log=True, invert=True)
    df["signal_score"] = minmax_score(df["pl_trandep"], log=True)
    df["repeat_score"] = minmax_score(df["pl_orbper"], log=True, invert=True)
    df["brightness_score"] = minmax_score(df["sy_tmag"].fillna(df["sy_vmag"]), invert=True)

    df["habitability_score"] = (
        0.45 * df["temp_score"] + 0.35 * df["radius_score"] + 0.20 * df["mass_score"]
    )
    df["detectability_score"] = (
        0.45 * df["signal_score"] + 0.35 * df["repeat_score"] + 0.20 * df["brightness_score"]
    )
    df["dark_forest_risk_score"] = (
        0.40 * df["habitability_score"]
        + 0.30 * df["distance_score"]
        + 0.30 * df["detectability_score"]
    ) * 100

    return df.sort_values("dark_forest_risk_score", ascending=False).reset_index(drop=True)

