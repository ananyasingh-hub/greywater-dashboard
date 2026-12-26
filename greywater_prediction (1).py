"""Greywater screening helpers used by the Streamlit dashboard.

Important scope:
- The existing trained classifier predicts an E. coli irrigation screen only.
- Other measurements feed transparent, configurable rule-based pre-screens.
- These rules are demonstration criteria, not regulatory standards or safety approval.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "greywater_model.pkl"

# Keep the original project field names so the existing CSV/model integration
# remains compatible.
FIELD_CONFIG = {
    "ph": {"label": "pH", "unit": "", "help": "Typical measurement range: 0–14."},
    "conductivity_us_cm": {"label": "Electrical conductivity", "unit": "µS/cm", "help": "Electrical conductivity of the sample."},
    "turbidity_fnu": {"label": "Turbidity", "unit": "FNU", "help": "Optical turbidity measurement."},
    "tss_mg_l": {"label": "Total suspended solids (TSS)", "unit": "mg/L", "help": "Suspended particles in the sample."},
    "tn_mg_l": {"label": "Total nitrogen (TN)", "unit": "mg/L", "help": "Total nitrogen concentration."},
    "nh4_4_mg_l": {"label": "Ammoniacal nitrogen", "unit": "mg/L", "help": "Ammoniacal nitrogen concentration."},
    "no23_n_mg_l": {"label": "Nitrate/nitrite nitrogen", "unit": "mg/L", "help": "Use the same reporting basis as your lab result."},
    "tp_mg_l": {"label": "Total phosphorus (TP)", "unit": "mg/L", "help": "Total phosphorus concentration."},
    "disp_mg_l": {"label": "Dissolved inorganic phosphorus", "unit": "mg/L", "help": "Optional measurement."},
    "bod7_mg_l": {"label": "BOD7", "unit": "mg/L", "help": "Seven-day biochemical oxygen demand; not interchangeable with BOD5."},
    "cod_mg_l": {"label": "Chemical oxygen demand (COD)", "unit": "mg/L", "help": "Chemical oxygen demand concentration."},
    "toc_mg_l": {"label": "Total organic carbon (TOC)", "unit": "mg/L", "help": "Optional measurement."},
    "doc_mg_l": {"label": "Dissolved organic carbon (DOC)", "unit": "mg/L", "help": "Optional measurement."},
    "na_mg_l": {"label": "Sodium", "unit": "mg/L", "help": "Sodium concentration."},
    "cl_mg_l": {"label": "Chloride", "unit": "mg/L", "help": "Chloride concentration."},
    "surfactants_mg_l": {"label": "Surfactants", "unit": "mg/L", "help": "Enter the lab-reported surfactant measurement."},
    "e_coli_cfu_100_ml": {"label": "E. coli", "unit": "CFU/100 mL", "help": "Required by the existing ML classifier."},
    "enterococci_cfu_100_ml": {"label": "Enterococci", "unit": "CFU/100 mL", "help": "Optional microbiological measurement."},
}

NUMERIC_FIELDS = list(FIELD_CONFIG)
MODEL_FEATURES = ["e_coli_cfu_100_ml"]

# These are project/demo screening cut-offs retained from the existing helper.
# They are deliberately labelled as configured criteria, not official standards.
NONPOTABLE_LIMITS = [
    ("pH", "ph", "6.5–8.5", lambda x: 6.5 <= x <= 8.5),
    ("Turbidity", "turbidity_fnu", "≤ 10 FNU", lambda x: x <= 10),
    ("BOD7", "bod7_mg_l", "≤ 20 mg/L", lambda x: x <= 20),
    ("COD", "cod_mg_l", "≤ 100 mg/L", lambda x: x <= 100),
    ("Sodium", "na_mg_l", "≤ 75 mg/L", lambda x: x <= 75),
    ("TSS", "tss_mg_l", "≤ 20 mg/L", lambda x: x <= 20),
    ("Chloride", "cl_mg_l", "≤ 100 mg/L", lambda x: x <= 100),
    ("Conductivity", "conductivity_us_cm", "≤ 750 µS/cm", lambda x: x <= 750),
    ("Total nitrogen", "tn_mg_l", "≤ 20 mg/L", lambda x: x <= 20),
    ("Ammoniacal nitrogen", "nh4_4_mg_l", "≤ 5 mg/L", lambda x: x <= 5),
    ("Nitrate/nitrite nitrogen", "no23_n_mg_l", "≤ 10 mg/L", lambda x: x <= 10),
    ("Total phosphorus", "tp_mg_l", "≤ 5 mg/L", lambda x: x <= 5),
    ("Surfactants", "surfactants_mg_l", "≤ 0.2 mg/L", lambda x: x <= 0.2),
    ("E. coli", "e_coli_cfu_100_ml", "0 CFU/100 mL for this demo screen", lambda x: x == 0),
]

LAUNDRY_LIMITS = [
    ("BOD7 (proxy only)", "bod7_mg_l", "≤ 10 mg/L", lambda x: x <= 10),
    ("TSS", "tss_mg_l", "≤ 10 mg/L", lambda x: x <= 10),
    ("E. coli", "e_coli_cfu_100_ml", "≤ 10 CFU/100 mL", lambda x: x <= 10),
]


def _normalise_sample(sample: dict[str, Any]) -> dict[str, float | None]:
    if not isinstance(sample, dict):
        raise ValueError("Sample must be a dictionary of field names and values.")

    values: dict[str, float | None] = {}
    for name in NUMERIC_FIELDS:
        raw = sample.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            values[name] = None
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{FIELD_CONFIG[name]['label']} must be numeric.") from None
        if not math.isfinite(value):
            raise ValueError(f"{FIELD_CONFIG[name]['label']} must be a finite number.")
        if value < 0:
            raise ValueError(f"{FIELD_CONFIG[name]['label']} cannot be negative.")
        if name == "ph" and not 0 <= value <= 14:
            raise ValueError("pH must be between 0 and 14.")
        values[name] = value
    return values


@lru_cache(maxsize=1)
def _load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH.name}")
    model = joblib.load(MODEL_PATH)
    feature_count = getattr(model, "n_features_in_", None)
    if not hasattr(model, "predict") or feature_count != len(MODEL_FEATURES):
        raise ValueError(
            "The saved classifier does not match the expected one-feature model "
            f"({', '.join(MODEL_FEATURES)})."
        )
    return model


def _evaluate_limits(values, limit_definitions):
    rows = []
    failed = []
    missing = []
    for label, field, criterion, passes in limit_definitions:
        value = values[field]
        if value is None:
            status = "Not provided"
            missing.append(label)
            displayed_value = "—"
        else:
            passed = bool(passes(value))
            status = "Within configured limit" if passed else "Outside configured limit"
            displayed_value = value
            if not passed:
                failed.append(label)
        rows.append({
            "Parameter": label,
            "Measured value": displayed_value,
            "Screening criterion": criterion,
            "Result": status,
        })

    passed_count = sum(row["Result"] == "Within configured limit" for row in rows)
    evaluated_count = len(rows) - len(missing)
    if failed:
        overall = "Outside configured screening limits"
    elif missing:
        overall = "Insufficient measurements"
    else:
        overall = "Within configured screening limits"
    return {
        "status": overall,
        "failed": failed,
        "missing": missing,
        "checks": rows,
        "passed_count": passed_count,
        "evaluated_count": evaluated_count,
        "total_count": len(rows),
    }


def predict_greywater(sample: dict[str, Any]) -> dict[str, Any]:
    """Evaluate one submitted sample and return ML + separate rule-screen results."""
    values = _normalise_sample(sample)
    ecoli = values["e_coli_cfu_100_ml"]

    # ML model remains intentionally scoped to the one feature it was trained on.
    if ecoli is None:
        irrigation_prediction = "Not assessable — E. coli measurement missing"
        model_status = "E. coli input missing"
    else:
        try:
            model = _load_model()
            irrigation_prediction = str(model.predict([[ecoli]])[0])
            model_status = "Prediction generated"
        except Exception as exc:
            # Keep rule-based screens usable even if the saved pickle is missing,
            # incompatible with the current environment, or fails during predict().
            irrigation_prediction = "Unavailable"
            model_status = f"{type(exc).__name__}: {exc}"

    nonpotable = _evaluate_limits(values, NONPOTABLE_LIMITS)
    laundry = _evaluate_limits(values, LAUNDRY_LIMITS)

    if ecoli is None:
        drinking_status = "Not assessable — E. coli measurement missing"
        drinking_message = "The E. coli result is missing. Do not interpret this sample as potable."
    elif ecoli > 0:
        drinking_status = "Fails the E. coli screen"
        drinking_message = "E. coli was detected. This sample must not be considered drinking water."
    else:
        drinking_status = "E. coli not detected; full assessment still required"
        drinking_message = (
            "E. coli was not detected in the submitted result, but this is not a complete "
            "drinking-water assessment. Do not consider greywater potable."
        )

    provided_count = sum(value is not None for value in values.values())
    return {
        "prediction": irrigation_prediction,
        "irrigation_screen": irrigation_prediction,
        "model_status": model_status,
        "required_ml_features": MODEL_FEATURES,
        "irrigation_scope": "Existing ML model: E. coli only. It does not use pH, turbidity, or the other measurements.",
        "nonpotable_screen": nonpotable["status"],
        "nonpotable_failed_parameters": nonpotable["failed"],
        "nonpotable_missing_parameters": nonpotable["missing"],
        "nonpotable_checks": nonpotable["checks"],
        "nonpotable_passed_count": nonpotable["passed_count"],
        "nonpotable_evaluated_count": nonpotable["evaluated_count"],
        "nonpotable_total_count": nonpotable["total_count"],
        # Backwards-compatible keys for any older UI code using these names.
        "toilet_flushing_screen": nonpotable["status"],
        "toilet_screen_failed_parameters": nonpotable["failed"],
        "toilet_screen_missing_parameters": nonpotable["missing"],
        "laundry_reuse_screen": laundry["status"],
        "laundry_screen_failed_parameters": laundry["failed"],
        "laundry_screen_missing_parameters": laundry["missing"],
        "laundry_checks": laundry["checks"],
        "laundry_passed_count": laundry["passed_count"],
        "laundry_evaluated_count": laundry["evaluated_count"],
        "laundry_total_count": laundry["total_count"],
        "drinking_water_screen": drinking_status,
        "drinking_water_message": drinking_message,
        "provided_parameter_count": provided_count,
        "warning": (
            "Demonstration screening only. The configured cut-offs are not a substitute for "
            "applicable standards, validated treatment, or laboratory approval. No result here "
            "certifies water as safe for reuse or drinking."
        ),
    }
