"""
connectors/worldbank.py
─────────────────────────────────────────────────────────────────────────────
Pulls NCD-related development indicators from the World Bank Open Data API.
Covers the EAP country list from the "A Healthy Future" report.

API docs: https://datahelpdesk.worldbank.org/knowledgebase/articles/889392
Base URL : https://api.worldbank.org/v2
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from typing import Optional
import pandas as pd
from config import (
    get_logger, WORLDBANK_API_BASE,
    WORLDBANK_INDICATORS, EAP_COUNTRIES,
)
from models.schema import PopulationRecord
from utils.http import fetch

logger = get_logger(__name__)


class WorldBankConnector:
    """
    Fetches World Bank indicator data for EAP + Bangladesh and returns
    normalised PopulationRecord objects.

    Usage:
        conn = WorldBankConnector()
        df   = conn.fetch_all()
    """

    BASE = WORLDBANK_API_BASE

    def fetch_indicator(
        self,
        wb_code: str,
        indicator_name: str,
        countries: Optional[list[str]] = None,
        year_from: int = 2000,
        year_to:   int = 2023,
    ) -> list[PopulationRecord]:
        """
        Fetch one indicator for all specified ISO3 country codes.
        The WB API accepts a semicolon-joined list of country codes.
        """
        countries = countries or EAP_COUNTRIES
        country_str = ";".join(countries)
        url = f"{self.BASE}/country/{country_str}/indicator/{wb_code}"

        params = {
            "format":  "json",
            "per_page": 1000,
            "mrv":     year_to - year_from + 1,  # most recent N values
            "date":    f"{year_from}:{year_to}",
        }

        logger.info("World Bank — fetching %s (%s)", wb_code, indicator_name)

        try:
            raw = fetch(url, params=params)
        except RuntimeError as exc:
            logger.error("World Bank fetch failed for %s: %s", wb_code, exc)
            return []

        # WB returns [metadata_dict, [data_array]]
        if not isinstance(raw, list) or len(raw) < 2:
            logger.warning("Unexpected World Bank response shape for %s", wb_code)
            return []

        data_array = raw[1] or []
        records = []
        for row in data_array:
            if row.get("value") is None:
                continue

            records.append(PopulationRecord(
                source         = "worldbank",
                country_iso3   = row.get("countryiso3code") or row.get("country", {}).get("id"),
                country_name   = row.get("country", {}).get("value"),
                year           = _safe_int(row.get("date")),
                sex            = "Both",
                age_group      = "All ages",
                indicator_code = wb_code,
                indicator_name = indicator_name,
                metric_type    = "prevalence",
                value          = _safe_float(row.get("value")),
                unit           = "%",
            ))

        logger.info("  → %s records for %s", len(records), wb_code)
        return records

    def fetch_all(
        self,
        countries: Optional[list[str]] = None,
        year_from: int = 2000,
        year_to:   int = 2023,
    ) -> pd.DataFrame:
        """Fetch all WORLDBANK_INDICATORS for all EAP countries."""
        all_records = []
        for name, code in WORLDBANK_INDICATORS.items():
            records = self.fetch_indicator(code, name, countries, year_from, year_to)
            all_records.extend(records)

        if not all_records:
            logger.warning("World Bank returned no records")
            return pd.DataFrame()

        df = pd.DataFrame([r.__dict__ for r in all_records])
        logger.info(
            "World Bank — %s records | %s countries | %s indicators",
            len(df),
            df["country_iso3"].nunique(),
            df["indicator_code"].nunique(),
        )
        return df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_float(val) -> Optional[float]:
    try:
        return float(val) if val is not None else None
    except (ValueError, TypeError):
        return None

def _safe_int(val) -> Optional[int]:
    try:
        return int(str(val)[:4]) if val else None   # handles "2020" and "2020Q1"
    except (ValueError, TypeError):
        return None


# ── CLI smoke-test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    conn = WorldBankConnector()
    df = conn.fetch_all(year_from=2015, year_to=2023)
    print(df[["country_iso3","country_name","year","indicator_name","value"]].head(10))
    print(f"\nShape: {df.shape}")
