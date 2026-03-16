"""
ingestion_pipeline.py
─────────────────────────────────────────────────────────────────────────────
Layer 1 Orchestrator — runs all connectors and loads results into the
feature store (PostgreSQL) or exports to Parquet for offline training.

Run modes
─────────
  python ingestion_pipeline.py --mode historical   # full historical load
  python ingestion_pipeline.py --mode realtime     # inference-time pull
  python ingestion_pipeline.py --mode dry-run      # fetch + print, no DB write

Scheduling
──────────
  Wire this into Airflow or Snakemake.  Historical mode runs monthly;
  realtime mode runs on-demand per patient inference request.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
import pandas as pd

# ── Try importing SQLAlchemy (optional in dry-run) ────────────────────────────
try:
    from sqlalchemy import create_engine
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False

from config import get_logger, DATABASE_URL
from connectors.who_gho      import WHOGHOConnector
from connectors.cdc          import CDCConnector
from connectors.local_files  import IHMEGBDConnector, MendeleyCAIRConnector
from connectors.worldbank    import WorldBankConnector
from connectors.realtime     import OpenAQConnector, ValidicConnector

logger = get_logger("ingestion_pipeline")

# Output directory for Parquet exports
EXPORT_DIR = Path("data/processed")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Historical ingestion
# ══════════════════════════════════════════════════════════════════════════════

def run_historical(year_from: int = 2010, year_to: int = 2023) -> dict[str, pd.DataFrame]:
    """
    Pull all historical datasets.
    Returns a dict of {table_name: DataFrame}.
    """
    logger.info("═══ Starting HISTORICAL ingestion %s–%s ═══", year_from, year_to)
    results: dict[str, pd.DataFrame] = {}

    # 1. WHO GHO — population NCD prevalence
    logger.info("── WHO GHO ──────────────────────────────────────────")
    try:
        df = WHOGHOConnector().fetch_all(year_from, year_to)
        results["population_who_gho"] = df
        logger.info("WHO GHO: %s rows", len(df))
    except Exception as exc:
        logger.error("WHO GHO failed: %s", exc)

    # 2. CDC CDI — US chronic disease indicators
    logger.info("── CDC CDI ──────────────────────────────────────────")
    try:
        df = CDCConnector().fetch_cdi(year_from=year_from, year_to=year_to)
        results["population_cdc_cdi"] = df
        logger.info("CDC CDI: %s rows", len(df))
    except Exception as exc:
        logger.error("CDC CDI failed: %s", exc)

    # 3. CDC BRFSS — US behavioural risk factors
    logger.info("── CDC BRFSS ─────────────────────────────────────────")
    try:
        df = CDCConnector().fetch_brfss(year_from=year_from, year_to=year_to)
        results["population_cdc_brfss"] = df
        logger.info("CDC BRFSS: %s rows", len(df))
    except Exception as exc:
        logger.error("CDC BRFSS failed: %s", exc)

    # 4. IHME GBD — global burden of disease (local files)
    logger.info("── IHME GBD ──────────────────────────────────────────")
    try:
        df = IHMEGBDConnector().load()
        results["population_ihme_gbd"] = df
        logger.info("IHME GBD: %s rows", len(df))
    except Exception as exc:
        logger.error("IHME GBD failed: %s", exc)

    # 5. Mendeley CAIR-CVD-2025 — individual patient records (local file)
    logger.info("── Mendeley CAIR-CVD ─────────────────────────────────")
    try:
        df = MendeleyCAIRConnector().load()
        results["individual_training"] = df
        logger.info("Mendeley CAIR-CVD: %s rows", len(df))
    except Exception as exc:
        logger.error("Mendeley CAIR-CVD failed: %s", exc)

    # 6. World Bank EAP — development + NCD indicators
    logger.info("── World Bank ────────────────────────────────────────")
    try:
        df = WorldBankConnector().fetch_all(year_from=year_from, year_to=year_to)
        results["population_worldbank"] = df
        logger.info("World Bank: %s rows", len(df))
    except Exception as exc:
        logger.error("World Bank failed: %s", exc)

    logger.info("═══ Historical ingestion complete — %s datasets ═══", len(results))
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Real-time ingestion (inference-time)
# ══════════════════════════════════════════════════════════════════════════════

def run_realtime(
    patient_id: str   = None,
    country_iso2: str = "BD",
    latitude: float   = None,
    longitude: float  = None,
) -> dict[str, pd.DataFrame]:
    """
    Pull real-time data for inference.
    Returns env + individual DataFrames for the scoring pipeline.
    """
    logger.info("═══ Starting REALTIME ingestion ═══")
    results: dict[str, pd.DataFrame] = {}

    # Environment signal
    aq = OpenAQConnector()
    if latitude and longitude:
        df_env = aq.fetch_by_location(latitude, longitude)
    else:
        df_env = aq.fetch_by_country(country_iso2)
    results["realtime_environment"] = df_env

    # Patient biometrics
    df_pat = ValidicConnector().fetch_latest(patient_id=patient_id)
    results["realtime_individual"] = df_pat

    logger.info(
        "Real-time: %s env readings | %s patient records",
        len(df_env), len(df_pat)
    )
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Sink: write to DB or export to Parquet
# ══════════════════════════════════════════════════════════════════════════════

def sink_to_db(results: dict[str, pd.DataFrame]) -> None:
    if not SQLALCHEMY_AVAILABLE:
        logger.warning(
            "sqlalchemy not installed — cannot write to DB. "
            "Run: pip install sqlalchemy psycopg2-binary"
        )
        return

    engine = create_engine(DATABASE_URL)
    for table_name, df in results.items():
        if df.empty:
            logger.warning("Skipping empty table: %s", table_name)
            continue
        try:
            df.to_sql(
                table_name, engine,
                if_exists="append",
                index=False,
                chunksize=5000,
            )
            logger.info("DB — wrote %s rows → %s", len(df), table_name)
        except Exception as exc:
            logger.error("DB write failed for %s: %s", table_name, exc)


def sink_to_parquet(results: dict[str, pd.DataFrame]) -> None:
    """Export each DataFrame as a timestamped Parquet file (for offline training)."""
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    for table_name, df in results.items():
        if df.empty:
            continue
        out_path = EXPORT_DIR / f"{table_name}_{ts}.parquet"
        df.to_parquet(out_path, index=False)
        logger.info("Parquet — wrote %s rows → %s", len(df), out_path)


def print_summary(results: dict[str, pd.DataFrame]) -> None:
    print("\n" + "═" * 60)
    print("  LAYER 1 INGESTION SUMMARY")
    print("═" * 60)
    total_rows = 0
    for name, df in results.items():
        rows = len(df)
        cols = len(df.columns) if not df.empty else 0
        status = "✓" if rows > 0 else "✗ empty"
        print(f"  {status:8s}  {name:<35s}  {rows:>7,} rows  {cols} cols")
        total_rows += rows
    print("─" * 60)
    print(f"  {'TOTAL':44s}  {total_rows:>7,} rows")
    print("═" * 60 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Layer 1 Ingestion Pipeline")
    parser.add_argument(
        "--mode",
        choices=["historical", "realtime", "dry-run"],
        default="dry-run",
        help="historical = full training pull | realtime = inference pull | dry-run = fetch + print only",
    )
    parser.add_argument("--year-from", type=int, default=2010)
    parser.add_argument("--year-to",   type=int, default=2023)
    parser.add_argument("--sink",      choices=["db", "parquet", "none"], default="parquet")
    parser.add_argument("--patient-id", type=str, default=None)
    parser.add_argument("--country",    type=str, default="BD")
    args = parser.parse_args()

    if args.mode in ("historical", "dry-run"):
        results = run_historical(args.year_from, args.year_to)
    else:
        results = run_realtime(
            patient_id   = args.patient_id,
            country_iso2 = args.country,
        )

    print_summary(results)

    if args.mode != "dry-run":
        if args.sink == "db":
            sink_to_db(results)
        elif args.sink == "parquet":
            sink_to_parquet(results)


if __name__ == "__main__":
    main()
