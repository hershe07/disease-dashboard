"""
connectors/realtime.py
─────────────────────────────────────────────────────────────────────────────
Real-time data connectors for inference-time inputs:

  1. OpenAQConnector   — air quality (PM2.5, PM10, NO2, O3) via OpenAQ v3 API
  2. ValidicConnector  — wearable + EHR patient biometrics via Validic v1 API

These are called at inference time (not training time) to provide the
live feature vector that the trained model scores against.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from typing import Optional
from datetime import datetime, timezone
import pandas as pd

from config import (
    get_logger,
    OPENAQ_API_KEY, OPENAQ_BASE_URL,
    VALIDIC_ORG_ID, VALIDIC_TOKEN, VALIDIC_BASE_URL,
)
from models.schema import EnvironmentRecord, IndividualRecord
from utils.http import fetch

logger = get_logger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# 1. OpenAQ — real-time air quality
# ══════════════════════════════════════════════════════════════════════════════

class OpenAQConnector:
    """
    Fetches latest air quality readings from the OpenAQ v3 API.
    Used to populate the environmental feature vector at inference time.

    API docs: https://docs.openaq.org/
    Requires a free API key: https://explore.openaq.org/register
    """

    PARAMETERS = ["pm25", "pm10", "no2", "o3", "co"]

    def __init__(self):
        if not OPENAQ_API_KEY:
            logger.warning(
                "OPENAQ_API_KEY not set — requests may be rate-limited. "
                "Register free at https://explore.openaq.org/register"
            )
        self._headers = {"X-API-Key": OPENAQ_API_KEY} if OPENAQ_API_KEY else {}

    def fetch_by_country(
        self,
        country_iso2: str,
        limit: int = 100,
    ) -> pd.DataFrame:
        """
        Fetch latest AQI measurements for a given ISO2 country code.
        Returns a DataFrame of EnvironmentRecord objects.
        """
        logger.info("OpenAQ — fetching latest readings for country: %s", country_iso2)

        url = f"{OPENAQ_BASE_URL}/measurements"
        params = {
            "countries_id": country_iso2,
            "limit":        min(limit, 1000),
            "order_by":     "datetime",
            "sort_order":   "desc",
            "parameters":   ",".join(self.PARAMETERS),
        }

        try:
            raw = fetch(url, params=params, headers=self._headers)
        except RuntimeError as exc:
            logger.error("OpenAQ fetch failed: %s", exc)
            return pd.DataFrame()

        results = raw.get("results", [])
        records = []
        for item in results:
            coords = item.get("coordinates") or {}
            records.append(EnvironmentRecord(
                source       = "openaq",
                location_id  = str(item.get("locationId", "")),
                city         = item.get("location"),
                country_iso2 = country_iso2,
                latitude     = _safe_float(coords.get("latitude")),
                longitude    = _safe_float(coords.get("longitude")),
                parameter    = item.get("parameter"),
                value        = _safe_float(item.get("value")),
                unit         = item.get("unit"),
                measured_at  = _parse_dt(item.get("date", {}).get("utc")),
            ))

        df = pd.DataFrame([r.__dict__ for r in records])
        logger.info("OpenAQ — %s readings fetched for %s", len(df), country_iso2)
        return df

    def fetch_by_location(
        self,
        latitude:  float,
        longitude: float,
        radius_m:  int = 10_000,
    ) -> pd.DataFrame:
        """
        Fetch latest readings within `radius_m` metres of a lat/lon.
        Useful for patient-level environmental context.
        """
        logger.info(
            "OpenAQ — fetching readings within %sm of (%.4f, %.4f)",
            radius_m, latitude, longitude
        )

        url = f"{OPENAQ_BASE_URL}/measurements"
        params = {
            "coordinates": f"{latitude},{longitude}",
            "radius":      radius_m,
            "limit":       100,
            "order_by":    "datetime",
            "sort_order":  "desc",
        }

        try:
            raw = fetch(url, params=params, headers=self._headers)
        except RuntimeError as exc:
            logger.error("OpenAQ location fetch failed: %s", exc)
            return pd.DataFrame()

        results = raw.get("results", [])
        records = []
        for item in results:
            coords = item.get("coordinates") or {}
            records.append(EnvironmentRecord(
                source       = "openaq",
                location_id  = str(item.get("locationId", "")),
                latitude     = _safe_float(coords.get("latitude")),
                longitude    = _safe_float(coords.get("longitude")),
                parameter    = item.get("parameter"),
                value        = _safe_float(item.get("value")),
                unit         = item.get("unit"),
                measured_at  = _parse_dt(item.get("date", {}).get("utc")),
            ))

        df = pd.DataFrame([r.__dict__ for r in records])
        return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. Validic — real-time wearable + EHR biometrics
# ══════════════════════════════════════════════════════════════════════════════

class ValidicConnector:
    """
    Fetches real-time biometric data from the Validic v1 API.
    Validic aggregates 600+ wearable devices + Epic/Cerner EHR integrations.

    API docs: https://docs.validic.com/
    Requires an org ID and token from https://app.validic.com/

    Returns IndividualRecord objects suitable for direct model inference.
    """

    RECORD_TYPES = ["biometrics", "routine", "diabetes"]

    def __init__(self):
        if not VALIDIC_TOKEN:
            logger.warning(
                "VALIDIC_TOKEN not set — Validic connector will return empty results. "
                "Sign up at https://validic.com/"
            )
        self._headers = {
            "Authorization": f"Bearer {VALIDIC_TOKEN}",
            "Content-Type":  "application/json",
        }

    def fetch_latest(
        self,
        patient_id:      Optional[str] = None,
        record_type:     str           = "biometrics",
        limit:           int           = 50,
    ) -> pd.DataFrame:
        """
        Fetch the most recent biometric records.
        If patient_id is provided, scope to that user.
        Supported record_type: 'biometrics', 'routine', 'diabetes'
        """
        if not VALIDIC_ORG_ID or not VALIDIC_TOKEN:
            logger.error("Validic credentials not configured")
            return pd.DataFrame()

        if patient_id:
            url = (
                f"{VALIDIC_BASE_URL}/orgs/{VALIDIC_ORG_ID}/"
                f"users/{patient_id}/{record_type}.json"
            )
        else:
            url = (
                f"{VALIDIC_BASE_URL}/orgs/{VALIDIC_ORG_ID}/"
                f"{record_type}.json"
            )

        params = {"limit": limit}

        logger.info(
            "Validic — fetching %s records%s",
            record_type,
            f" for patient {patient_id}" if patient_id else "",
        )

        try:
            raw = fetch(url, params=params, headers=self._headers)
        except RuntimeError as exc:
            logger.error("Validic fetch failed: %s", exc)
            return pd.DataFrame()

        data = raw.get(record_type, [])
        records = self._parse_biometrics(data, patient_id)

        df = pd.DataFrame([r.__dict__ for r in records])
        logger.info("Validic — %s records fetched", len(df))
        return df

    def _parse_biometrics(
        self,
        data: list[dict],
        patient_id: Optional[str],
    ) -> list[IndividualRecord]:
        """Map Validic biometric payload to IndividualRecord schema."""
        records = []
        for item in data:
            uid = patient_id or item.get("user_id") or item.get("uid")

            # Validic nests metrics inside the record; field names vary by device
            records.append(IndividualRecord(
                source       = "validic",
                patient_id   = str(uid) if uid else None,
                systolic_bp  = _safe_float(
                    item.get("systolic") or item.get("blood_pressure_systolic")
                ),
                diastolic_bp = _safe_float(
                    item.get("diastolic") or item.get("blood_pressure_diastolic")
                ),
                weight_kg    = _safe_float(item.get("weight")),
                bmi          = _safe_float(item.get("bmi")),
                fasting_glucose = _safe_float(
                    item.get("blood_glucose") or item.get("glucose")
                ),
                # SpO2 / heart rate can be added as custom fields later
                ingested_at  = _parse_dt(item.get("timestamp")) or datetime.now(timezone.utc),
            ))

        return records


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_float(val) -> Optional[float]:
    try:
        return float(val) if val is not None else None
    except (ValueError, TypeError):
        return None

def _parse_dt(val: Optional[str]) -> Optional[datetime]:
    if not val:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S+00:00", "%Y-%m-%d"):
        try:
            return datetime.strptime(val, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


# ── CLI smoke-test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== OpenAQ — Bangladesh (BD) ===")
    aq = OpenAQConnector()
    df_aq = aq.fetch_by_country("BD", limit=20)
    if not df_aq.empty:
        print(df_aq[["city","parameter","value","unit","measured_at"]].head())
    else:
        print("No data or API key not set.")

    print("\n=== Validic ===")
    val = ValidicConnector()
    df_val = val.fetch_latest(limit=5)
    if not df_val.empty:
        print(df_val[["patient_id","systolic_bp","diastolic_bp","bmi"]].head())
    else:
        print("No data — Validic credentials not configured.")
