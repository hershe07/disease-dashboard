"""
models/schema.py
─────────────────────────────────────────────────────────────────────────────
Canonical dataclass schemas that every connector must output.
All connectors normalise their raw data into one of these shapes before
handing it to the loader.  This decouples the ETL pipeline from source
format changes.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


@dataclass
class IndividualRecord:
    """
    One patient observation — feeds the bodily-similarity model.
    Maps to: CAIR-CVD-2025 (Mendeley) + Validic real-time stream.
    """
    source: str                          # e.g. "mendeley_cair_cvd", "validic"
    record_type: str = "individual"

    # Demographics
    patient_id: Optional[str]  = None   # anonymised; None for population datasets
    age: Optional[float]       = None
    sex: Optional[str]         = None   # "M" | "F" | "O"
    country_iso3: Optional[str]= None
    region: Optional[str]      = None

    # Biometrics
    systolic_bp: Optional[float]  = None
    diastolic_bp: Optional[float] = None
    bmi: Optional[float]          = None
    weight_kg: Optional[float]    = None
    height_m: Optional[float]     = None
    abdominal_circ_cm: Optional[float] = None

    # Lab values
    fasting_glucose: Optional[float]  = None
    total_cholesterol: Optional[float]= None
    hdl: Optional[float]              = None
    estimated_ldl: Optional[float]    = None

    # Lifestyle flags
    smoking_status: Optional[str]     = None   # "smoker" | "non-smoker" | "former"
    diabetes_status: Optional[str]    = None   # "yes" | "no"
    physical_activity: Optional[str]  = None   # "low" | "moderate" | "high"
    family_history_cvd: Optional[bool]= None

    # Labels (training targets)
    bp_category: Optional[str]        = None
    cvd_risk_level: Optional[str]     = None   # "low" | "moderate" | "high"
    cvd_risk_score: Optional[float]   = None

    ingested_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class PopulationRecord:
    """
    One population-level metric observation — feeds the env/lifestyle model
    and provides regional baseline calibration.
    Maps to: WHO GHO, CDC CDI, CDC BRFSS, IHME GBD, World Bank.
    """
    source: str
    record_type: str = "population"

    country_iso3: Optional[str] = None
    country_name: Optional[str] = None
    region: Optional[str]       = None   # sub-national where available
    year: Optional[int]         = None

    # Demographic breakdown
    age_group: Optional[str]    = None
    sex: Optional[str]          = None   # "Both" | "Male" | "Female"

    # Indicator
    indicator_code: Optional[str]  = None
    indicator_name: Optional[str]  = None
    metric_type: Optional[str]     = None  # "prevalence" | "incidence" | "mortality"
    value: Optional[float]         = None
    lower_ci: Optional[float]      = None
    upper_ci: Optional[float]      = None
    unit: Optional[str]            = None  # "%" | "per 100k" | "mean mmHg"

    ingested_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class EnvironmentRecord:
    """
    Real-time environmental signal for inference.
    Maps to: OpenAQ.
    """
    source: str = "openaq"
    record_type: str = "environment"

    location_id: Optional[str]   = None
    city: Optional[str]          = None
    country_iso2: Optional[str]  = None
    latitude: Optional[float]    = None
    longitude: Optional[float]   = None

    parameter: Optional[str]     = None  # "pm25" | "pm10" | "no2" | "o3"
    value: Optional[float]       = None
    unit: Optional[str]          = None
    measured_at: Optional[datetime] = None

    ingested_at: datetime = field(default_factory=datetime.utcnow)
