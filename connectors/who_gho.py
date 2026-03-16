"""
connectors/who_gho.py
─────────────────────────────────────────────────────────────────────────────
Pulls NCD prevalence indicators from the WHO Global Health Observatory
OData API and normalises them into PopulationRecord objects.

API docs: https://www.who.int/data/gho/info/gho-odata-api
Base URL : https://ghoapi.azureedge.net/api
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from typing import Optional
import pandas as pd
from config import get_logger, WHO_GHO_BASE_URL, WHO_INDICATORS
from models.schema import PopulationRecord
from utils.http import fetch

logger = get_logger(__name__)


class WHOGHOConnector:
    """
    Fetches one or all WHO NCD indicators and returns a DataFrame
    of normalised PopulationRecord dicts.

    Usage:
        conn = WHOGHOConnector()
        df   = conn.fetch_all()
    """

    BASE = WHO_GHO_BASE_URL

    def fetch_indicator(
        self,
        indicator_code: str,
        indicator_name: str,
        year_from: int = 2000,
        year_to: int   = 2023,
    ) -> list[PopulationRecord]:
        """
        Fetch all data for one indicator, filtered by year range.
        The WHO OData API returns JSON with a 'value' array.
        """
        url = f"{self.BASE}/{indicator_code}"
        params = {
            "$filter": f"TimeDim ge {year_from} and TimeDim le {year_to}",
            "$select": (
                "SpatialDim,SpatialDimType,TimeDim,"
                "Dim1,Dim2,NumericValue,Low,High"
            ),
            "$top": 10000,
        }

        logger.info("WHO GHO — fetching indicator: %s (%s)", indicator_code, indicator_name)

        try:
            raw = fetch(url, params=params)
        except RuntimeError as exc:
            logger.error("WHO GHO fetch failed for %s: %s", indicator_code, exc)
            return []

        records = []
        for row in raw.get("value", []):
            spatial_type = row.get("SpatialDimType", "")

            # Only keep country-level rows (COUNTRY), skip regions/global
            if spatial_type != "COUNTRY":
                continue

            dim1 = row.get("Dim1", "")  # usually sex: BTSX / MLE / FMLE
            dim2 = row.get("Dim2", "")  # usually age group

            sex_map = {"BTSX": "Both", "MLE": "Male", "FMLE": "Female", "": "Both"}

            records.append(PopulationRecord(
                source         = "who_gho",
                country_iso3   = row.get("SpatialDim"),
                year           = int(row.get("TimeDim", 0)),
                sex            = sex_map.get(dim1, dim1),
                age_group      = dim2 or "All ages",
                indicator_code = indicator_code,
                indicator_name = indicator_name,
                metric_type    = "prevalence",
                value          = _safe_float(row.get("NumericValue")),
                lower_ci       = _safe_float(row.get("Low")),
                upper_ci       = _safe_float(row.get("High")),
                unit           = "%",
            ))

        logger.info("  → %s records for %s", len(records), indicator_code)
        return records

    def fetch_all(
        self,
        year_from: int = 2000,
        year_to:   int = 2023,
    ) -> pd.DataFrame:
        """
        Fetch all indicators defined in config.WHO_INDICATORS.
        Returns a single normalised DataFrame ready for the feature store.
        """
        all_records = []
        for name, code in WHO_INDICATORS.items():
            records = self.fetch_indicator(code, name, year_from, year_to)
            all_records.extend(records)

        if not all_records:
            logger.warning("WHO GHO returned no records")
            return pd.DataFrame()

        df = pd.DataFrame([r.__dict__ for r in all_records])
        logger.info("WHO GHO — total records fetched: %s", len(df))
        return df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_float(val) -> Optional[float]:
    try:
        return float(val) if val is not None else None
    except (ValueError, TypeError):
        return None


# ── CLI smoke-test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    conn = WHOGHOConnector()
    df = conn.fetch_all(year_from=2015, year_to=2023)
    print(df.head(10).to_string())
    print(f"\nShape: {df.shape}")
    print(f"Indicators: {df['indicator_code'].unique()}")
    print(f"Countries:  {df['country_iso3'].nunique()} unique")
