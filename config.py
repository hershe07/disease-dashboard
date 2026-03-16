"""
config.py — centralised env + logging setup for Layer 1.
All connectors import from here.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load .env if present (dev); in prod, env vars are injected by the orchestrator
load_dotenv()

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_DIR   = Path(os.getenv("LOG_DIR", "logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "layer1.log"),
    ],
)

def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


# ── Database ──────────────────────────────────────────────────────────────────
DB_HOST     = os.getenv("DB_HOST", "localhost")
DB_PORT     = os.getenv("DB_PORT", "5432")
DB_NAME     = os.getenv("DB_NAME", "chronic_illness_db")
DB_USER     = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DATABASE_URL = (
    f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# ── WHO GHO ───────────────────────────────────────────────────────────────────
WHO_GHO_BASE_URL = os.getenv("WHO_GHO_BASE_URL", "https://ghoapi.azureedge.net/api")

# NCD indicators we care about
WHO_INDICATORS = {
    "BP_PREVALENCE":      "NCD_HYP_PREVALENCE_A",   # Hypertension prevalence (age-std)
    "DIABETES_PREVALENCE":"NCD_GLUC_04",              # Raised fasting blood glucose
    "OBESITY_BMI":        "NCD_BMI_30C",              # Obesity prevalence
    "CHOLESTEROL":        "NCD_CHOL_MEANC",           # Mean total cholesterol
    "PHYSICAL_INACTIVITY":"NCD_PAC_PREVALENCE",       # Insufficient physical activity
    "TOBACCO_USE":        "M_Est_smk_curr_std",       # Current tobacco use
}

# ── CDC ───────────────────────────────────────────────────────────────────────
CDC_APP_TOKEN      = os.getenv("CDC_APP_TOKEN", "")
CDC_CDI_ENDPOINT   = os.getenv("CDC_CDI_ENDPOINT",
                                "https://data.cdc.gov/resource/g4ie-h725.json")
CDC_BRFSS_ENDPOINT = os.getenv("CDC_BRFSS_ENDPOINT",
                                "https://data.cdc.gov/resource/dttw-5yxu.json")

# Topics we want from CDI
CDI_TOPICS = [
    "Cardiovascular Disease",
    "Diabetes",
    "Obesity",
    "Chronic Obstructive Pulmonary Disease",
    "Chronic Kidney Disease",
]

# BRFSS variables we care about
BRFSS_COLUMNS = [
    "locationdesc", "year", "class", "topic", "question",
    "response", "break_out", "break_out_category",
    "sample_size", "data_value", "confidence_limit_low",
    "confidence_limit_high", "data_value_type",
]

# ── IHME GBD (local files) ────────────────────────────────────────────────────
GBD_RAW_DIR = Path(os.getenv("GBD_RAW_DIR", "data/raw/gbd"))

GBD_CAUSES = [
    "Ischemic heart disease",
    "Stroke",
    "Diabetes mellitus type 2",
    "Chronic obstructive pulmonary disease",
    "Hypertensive heart disease",
    "Chronic kidney disease",
]

# ── Mendeley CAIR-CVD-2025 (local file) ──────────────────────────────────────
MENDELEY_RAW_DIR = Path(os.getenv("MENDELEY_RAW_DIR", "data/raw/mendeley"))

MENDELEY_EXPECTED_COLUMNS = [
    "Sex", "Age", "Weight (kg)", "Height (m)", "BMI",
    "Abdominal Circumference (cm)", "BP",
    "Total Cholesterol", "HDL", "Fasting Blood Sugar",
    "Smoking Status", "Diabetes Status", "Physical Activity Level",
    "Family History of CVD", "CVD Risk Level",
    "Systolic BP", "Diastolic BP", "Blood Pressure Category",
    "Estimated LDL", "CVD Risk Score",
]

# ── World Bank ────────────────────────────────────────────────────────────────
WORLDBANK_API_BASE = os.getenv("WORLDBANK_API_BASE", "https://api.worldbank.org/v2")

WORLDBANK_INDICATORS = {
    "DIABETES_PREVALENCE": "SH.STA.DIAB.ZS",
    "HYPERTENSION_MORT":   "SH.DTH.NCOM.ZS",    # NCD share of total deaths
    "HEALTH_EXPENDITURE":  "SH.XPD.CHEX.GD.ZS", # Health expenditure % GDP
    "URBAN_POPULATION":    "SP.URB.TOTL.IN.ZS",  # Urbanisation (lifestyle proxy)
    "OBESITY_PREVALENCE":  "SH.STA.OWAD.ZS",
}

# EAP countries from the World Bank report (ISO3)
EAP_COUNTRIES = [
    "BGD", "CHN", "IDN", "KHM", "LAO", "MMR",
    "MNG", "MYS", "PHL", "THA", "TLS", "VNM",
]

# ── OpenAQ (real-time env) ────────────────────────────────────────────────────
OPENAQ_API_KEY  = os.getenv("OPENAQ_API_KEY", "")
OPENAQ_BASE_URL = os.getenv("OPENAQ_BASE_URL", "https://api.openaq.org/v3")

# ── Validic (real-time wearables) ─────────────────────────────────────────────
VALIDIC_ORG_ID    = os.getenv("VALIDIC_ORG_ID", "")
VALIDIC_TOKEN     = os.getenv("VALIDIC_TOKEN", "")
VALIDIC_BASE_URL  = os.getenv("VALIDIC_BASE_URL", "https://app.validic.com/v1")
