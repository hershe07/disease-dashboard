"""
connectors/local_files.py
─────────────────────────────────────────────────────────────────────────────
Connectors for datasets that require manual download:

  1. IHME GBD  — https://vizhub.healthdata.org/gbd-results/
     Place exported CSVs in data/raw/gbd/

  2. Mendeley CAIR-CVD-2025 — https://data.mendeley.com/datasets/d9scg7j8fp/1
     Place the CSV in data/raw/mendeley/

Both connectors auto-discover CSV files in their configured directories,
validate expected columns, clean the data, and return normalised DataFrames.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np

from config import (
    get_logger,
    GBD_RAW_DIR, GBD_CAUSES,
    MENDELEY_RAW_DIR, MENDELEY_EXPECTED_COLUMNS,
)
from models.schema import PopulationRecord, IndividualRecord

logger = get_logger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 1. IHME GBD connector
# ══════════════════════════════════════════════════════════════════════════════

class IHMEGBDConnector:
    """
    Reads all CSV files exported from the IHME GBD Results Tool and
    normalises them into PopulationRecord objects.

    GBD CSV columns (standard export):
      measure_name, location_name, location_id, sex_name, age_name,
      cause_name, metric_name, year, val, upper, lower
    """

    REQUIRED_COLS = {
        "measure_name", "location_name", "sex_name",
        "age_name", "cause_name", "metric_name", "year",
        "val", "upper", "lower",
    }

    def load(self, causes: Optional[list[str]] = None) -> pd.DataFrame:
        causes = causes or GBD_CAUSES
        raw_dir = Path(GBD_RAW_DIR)

        if not raw_dir.exists():
            logger.warning(
                "GBD raw directory not found: %s\n"
                "Download data from https://vizhub.healthdata.org/gbd-results/ "
                "and place CSVs in that folder.", raw_dir
            )
            return pd.DataFrame()

        csv_files = list(raw_dir.glob("*.csv"))
        if not csv_files:
            logger.warning("No CSV files found in %s", raw_dir)
            return pd.DataFrame()

        frames = []
        for f in csv_files:
            logger.info("GBD — reading %s", f.name)
            try:
                df = pd.read_csv(f, low_memory=False)
            except Exception as exc:
                logger.error("Failed to read %s: %s", f, exc)
                continue

            # Normalise column names
            df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

            missing = self.REQUIRED_COLS - set(df.columns)
            if missing:
                logger.warning("Skipping %s — missing columns: %s", f.name, missing)
                continue

            # Filter to NCD causes we care about
            if causes:
                df = df[df["cause_name"].isin(causes)]
                if df.empty:
                    continue

            frames.append(df)

        if not frames:
            return pd.DataFrame()

        raw = pd.concat(frames, ignore_index=True)

        # Normalise into PopulationRecord
        records = []
        for _, row in raw.iterrows():
            metric = row["metric_name"].lower()
            if "percent" in metric:
                unit = "%"
            elif "rate" in metric:
                unit = "per 100k"
            else:
                unit = "count"

            records.append(PopulationRecord(
                source         = "ihme_gbd",
                country_name   = row.get("location_name"),
                year           = _safe_int(row.get("year")),
                sex            = _normalise_sex(row.get("sex_name", "")),
                age_group      = str(row.get("age_name", "")),
                indicator_code = None,
                indicator_name = (
                    f"{row.get('cause_name')} — "
                    f"{row.get('measure_name')} ({row.get('metric_name')})"
                ),
                metric_type    = row.get("measure_name", "").lower(),
                value          = _safe_float(row.get("val")),
                lower_ci       = _safe_float(row.get("lower")),
                upper_ci       = _safe_float(row.get("upper")),
                unit           = unit,
            ))

        df_out = pd.DataFrame([r.__dict__ for r in records])
        logger.info("GBD — %s records loaded across %s causes", len(df_out),
                    df_out["indicator_name"].nunique())
        return df_out


# ══════════════════════════════════════════════════════════════════════════════
# 2. Mendeley CAIR-CVD-2025 connector
# ══════════════════════════════════════════════════════════════════════════════

class MendeleyCAIRConnector:
    """
    Reads the CAIR-CVD-2025 CSV and returns a DataFrame of IndividualRecord
    objects — the primary training set for the bodily-similarity model.

    Dataset: https://data.mendeley.com/datasets/d9scg7j8fp/1
    Licence: CC BY 4.0
    """

    SMOKING_MAP = {
        "yes": "smoker", "1": "smoker", "current": "smoker",
        "no":  "non-smoker", "0": "non-smoker", "never": "non-smoker",
        "former": "former",
    }

    ACTIVITY_MAP = {
        "low":      "low",    "1": "low",    "inactive":   "low",
        "moderate": "moderate","2": "moderate","active":    "moderate",
        "high":     "high",   "3": "high",    "very active":"high",
    }

    def load(self) -> pd.DataFrame:
        raw_dir = Path(MENDELEY_RAW_DIR)

        if not raw_dir.exists():
            logger.warning(
                "Mendeley raw directory not found: %s\n"
                "Download from https://data.mendeley.com/datasets/d9scg7j8fp/1 "
                "and place the CSV in that folder.", raw_dir
            )
            return pd.DataFrame()

        csv_files = list(raw_dir.glob("*.csv"))
        if not csv_files:
            logger.warning("No CSV files found in %s", raw_dir)
            return pd.DataFrame()

        # Load first matching file
        filepath = csv_files[0]
        logger.info("Mendeley — reading %s", filepath.name)

        try:
            df_raw = pd.read_csv(filepath, low_memory=False)
        except Exception as exc:
            logger.error("Failed to read %s: %s", filepath, exc)
            return pd.DataFrame()

        # Strip whitespace from column names
        df_raw.columns = df_raw.columns.str.strip()

        logger.info("  Raw shape: %s  Columns: %s", df_raw.shape, list(df_raw.columns))

        records = []
        for idx, row in df_raw.iterrows():
            records.append(IndividualRecord(
                source          = "mendeley_cair_cvd",
                patient_id      = f"cair_{idx:05d}",
                country_iso3    = "BGD",   # Bangladesh
                region          = "Jamalpur",
                age             = _safe_float(_col(row, ["Age","age"])),
                sex             = _normalise_sex(str(_col(row, ["Sex","sex","Gender","gender"]) or "")),
                weight_kg       = _safe_float(_col(row, ["Weight (kg)","Weight","weight_kg"])),
                height_m        = _safe_float(_col(row, ["Height (m)","Height_m"])),
                bmi             = _safe_float(_col(row, ["BMI","bmi"])),
                abdominal_circ_cm = _safe_float(_col(row, ["Abdominal Circumference (cm)","AbdominalCirc"])),
                systolic_bp     = _safe_float(_col(row, ["Systolic BP","systolic_bp","Systolic"])),
                diastolic_bp    = _safe_float(_col(row, ["Diastolic BP","diastolic_bp","Diastolic"])),
                total_cholesterol = _safe_float(_col(row, ["Total Cholesterol","total_cholesterol"])),
                hdl             = _safe_float(_col(row, ["HDL","hdl"])),
                estimated_ldl   = _safe_float(_col(row, ["Estimated LDL","estimated_ldl"])),
                fasting_glucose = _safe_float(_col(row, ["Fasting Blood Sugar","fasting_glucose","FBS"])),
                smoking_status  = self._map_smoking(_col(row, ["Smoking Status","smoking_status","Smoking"])),
                diabetes_status = _yesno(_col(row, ["Diabetes Status","diabetes_status","Diabetes"])),
                physical_activity = self._map_activity(_col(row, ["Physical Activity Level","physical_activity"])),
                family_history_cvd = _bool_flag(_col(row, ["Family History of CVD","family_history_cvd"])),
                bp_category     = str(_col(row, ["Blood Pressure Category","bp_category"]) or ""),
                cvd_risk_level  = str(_col(row, ["CVD Risk Level","cvd_risk_level"]) or "").lower(),
                cvd_risk_score  = _safe_float(_col(row, ["CVD Risk Score","cvd_risk_score"])),
            ))

        df_out = pd.DataFrame([r.__dict__ for r in records])

        # Quality checks
        n_total = len(df_out)
        df_out = df_out.dropna(subset=["systolic_bp","diastolic_bp","bmi"])
        n_after = len(df_out)
        if n_total != n_after:
            logger.warning("Dropped %s rows with null BP/BMI", n_total - n_after)

        # Sanity range filters
        df_out = df_out[
            df_out["systolic_bp"].between(60, 300, inclusive="both") &
            df_out["diastolic_bp"].between(30, 200, inclusive="both") &
            df_out["bmi"].between(10, 80, inclusive="both")
        ]

        logger.info(
            "Mendeley CAIR-CVD — %s clean records | "
            "CVD risk distribution:\n%s",
            len(df_out),
            df_out["cvd_risk_level"].value_counts().to_string()
        )
        return df_out

    def _map_smoking(self, val) -> Optional[str]:
        if val is None:
            return None
        return self.SMOKING_MAP.get(str(val).lower().strip(), str(val).lower())

    def _map_activity(self, val) -> Optional[str]:
        if val is None:
            return None
        return self.ACTIVITY_MAP.get(str(val).lower().strip(), str(val).lower())


# ── Shared helpers ────────────────────────────────────────────────────────────

def _safe_float(val) -> Optional[float]:
    try:
        f = float(val)
        return None if np.isnan(f) else f
    except (ValueError, TypeError):
        return None

def _safe_int(val) -> Optional[int]:
    try:
        return int(float(val)) if val not in (None, "") else None
    except (ValueError, TypeError):
        return None

def _col(row, candidates: list[str]):
    """Return first matching column value from a list of candidate names."""
    for c in candidates:
        if c in row.index and pd.notna(row[c]):
            return row[c]
    return None

def _normalise_sex(raw: str) -> str:
    r = raw.lower().strip()
    if r in ("f", "female", "women", "woman"):
        return "Female"
    if r in ("m", "male", "men", "man"):
        return "Male"
    return "Both"

def _yesno(val) -> Optional[str]:
    if val is None:
        return None
    s = str(val).lower().strip()
    if s in ("yes", "1", "true", "positive"):
        return "yes"
    if s in ("no", "0", "false", "negative"):
        return "no"
    return None

def _bool_flag(val) -> Optional[bool]:
    r = _yesno(val)
    if r == "yes":
        return True
    if r == "no":
        return False
    return None


# ── CLI smoke-test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== GBD ===")
    gbd = IHMEGBDConnector().load()
    if not gbd.empty:
        print(gbd.head())
    else:
        print("No GBD data — place CSVs in", GBD_RAW_DIR)

    print("\n=== Mendeley CAIR-CVD ===")
    mendeley = MendeleyCAIRConnector().load()
    if not mendeley.empty:
        print(mendeley[["patient_id","age","sex","systolic_bp","bmi","cvd_risk_level"]].head())
    else:
        print("No Mendeley data — place CSV in", MENDELEY_RAW_DIR)
