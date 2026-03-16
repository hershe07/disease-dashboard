"""
connectors/cdc.py
─────────────────────────────────────────────────────────────────────────────
Pulls data from two CDC Socrata open-data endpoints:
  1. Chronic Disease Indicators (CDI)  — population prevalence by state/topic
  2. BRFSS                             — behavioural risk factor surveillance

Both return PopulationRecord objects.

Socrata API docs: https://dev.socrata.com/docs/endpoints.html
CDI dataset:  https://data.cdc.gov/resource/g4ie-h725.json
BRFSS dataset: https://data.cdc.gov/resource/dttw-5yxu.json
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from typing import Optional
import pandas as pd
from config import (
    get_logger,
    CDC_APP_TOKEN, CDC_CDI_ENDPOINT, CDC_BRFSS_ENDPOINT,
    CDI_TOPICS, BRFSS_COLUMNS,
)
from models.schema import PopulationRecord
from utils.http import fetch_paginated

logger = get_logger(__name__)

# CDC uses country code "US" but we store ISO3
_US_ISO3 = "USA"


class CDCConnector:
    """
    Fetches CDI and BRFSS datasets from CDC's Socrata API.

    Usage:
        conn = CDCConnector()
        cdi_df   = conn.fetch_cdi()
        brfss_df = conn.fetch_brfss()
    """

    def _headers(self) -> dict:
        """Add app token if configured (raises rate limits from ~1000 to ~1M/day)."""
        if CDC_APP_TOKEN:
            return {"X-App-Token": CDC_APP_TOKEN}
        return {}

    # ── CDI ──────────────────────────────────────────────────────────────────

    def fetch_cdi(
        self,
        topics: Optional[list[str]] = None,
        year_from: int = 2010,
        year_to:   int = 2023,
        max_records: int = 100_000,
    ) -> pd.DataFrame:
        """
        Pull CDI records for the given topic list and year range.
        Returns a normalised DataFrame of PopulationRecord dicts.
        """
        topics = topics or CDI_TOPICS

        all_records: list[PopulationRecord] = []

        for topic in topics:
            logger.info("CDC CDI — fetching topic: %s (%s–%s)", topic, year_from, year_to)

            # Socrata SoQL: filter by topic and year range
            where_clause = (
                f"topic='{topic}' "
                f"AND yearstart >= {year_from} "
                f"AND yearend <= {year_to}"
            )

            rows = fetch_paginated(
                url         = CDC_CDI_ENDPOINT,
                params      = {"$where": where_clause},
                headers     = self._headers(),
                max_records = max_records,
            )

            for row in rows:
                all_records.append(PopulationRecord(
                    source         = "cdc_cdi",
                    country_iso3   = _US_ISO3,
                    country_name   = "United States",
                    region         = row.get("locationdesc"),
                    year           = _safe_int(row.get("yearstart")),
                    age_group      = row.get("stratificationcategory1", "Overall"),
                    sex            = _map_sex(row.get("stratification1", "")),
                    indicator_code = row.get("questionid"),
                    indicator_name = row.get("question"),
                    metric_type    = row.get("datavaluetype", "").lower() or "prevalence",
                    value          = _safe_float(row.get("datavalue")),
                    lower_ci       = _safe_float(row.get("lowconfidencelimit")),
                    upper_ci       = _safe_float(row.get("highconfidencelimit")),
                    unit           = row.get("datavalueunit", "%"),
                ))

            logger.info("  → %s records for topic '%s'", len(rows), topic)

        df = pd.DataFrame([r.__dict__ for r in all_records])
        logger.info("CDC CDI — total records: %s", len(df))
        return df

    # ── BRFSS ─────────────────────────────────────────────────────────────────

    def fetch_brfss(
        self,
        year_from:   int = 2010,
        year_to:     int = 2023,
        max_records: int = 200_000,
    ) -> pd.DataFrame:
        """
        Pull BRFSS records — behavioural risk factors (smoking, obesity,
        physical inactivity, diabetes self-reports) by state + demographic.
        """
        logger.info("CDC BRFSS — fetching records %s–%s", year_from, year_to)

        # Filter to NCD-relevant classes only
        ncd_classes = (
            "Chronic Health Indicators",
            "Tobacco Use",
            "Physical Activity",
            "Overweight and Obesity",
            "Diabetes",
        )
        class_filter = " OR ".join([f"class='{c}'" for c in ncd_classes])
        where_clause = (
            f"({class_filter}) "
            f"AND year >= {year_from} "
            f"AND year <= {year_to}"
        )

        rows = fetch_paginated(
            url         = CDC_BRFSS_ENDPOINT,
            params      = {"$where": where_clause},
            headers     = self._headers(),
            max_records = max_records,
        )

        records: list[PopulationRecord] = []
        for row in rows:
            records.append(PopulationRecord(
                source         = "cdc_brfss",
                country_iso3   = _US_ISO3,
                country_name   = "United States",
                region         = row.get("locationdesc"),
                year           = _safe_int(row.get("year")),
                age_group      = row.get("break_out_category", "Overall"),
                sex            = _map_sex(row.get("break_out", "")),
                indicator_code = row.get("questionid"),
                indicator_name = row.get("question"),
                metric_type    = row.get("data_value_type", "prevalence").lower(),
                value          = _safe_float(row.get("data_value")),
                lower_ci       = _safe_float(row.get("confidence_limit_low")),
                upper_ci       = _safe_float(row.get("confidence_limit_high")),
                unit           = "%",
            ))

        df = pd.DataFrame([r.__dict__ for r in records])
        logger.info("CDC BRFSS — total records: %s", len(df))
        return df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_float(val) -> Optional[float]:
    try:
        return float(val) if val not in (None, "", "NaN") else None
    except (ValueError, TypeError):
        return None

def _safe_int(val) -> Optional[int]:
    try:
        return int(val) if val not in (None, "") else None
    except (ValueError, TypeError):
        return None

def _map_sex(raw: str) -> str:
    r = raw.lower()
    if "female" in r or "women" in r:
        return "Female"
    if "male" in r or "men" in r:
        return "Male"
    return "Both"


# ── CLI smoke-test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    conn = CDCConnector()

    print("=== CDI (first 5 rows) ===")
    cdi = conn.fetch_cdi(year_from=2020, year_to=2022, max_records=500)
    print(cdi[["region","year","indicator_name","value","unit"]].head())

    print("\n=== BRFSS (first 5 rows) ===")
    brfss = conn.fetch_brfss(year_from=2020, year_to=2022, max_records=500)
    print(brfss[["region","year","indicator_name","value","unit"]].head())
