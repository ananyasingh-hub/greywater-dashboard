"""Greywater screening predictions for the interface.

The learned model predicts only the WHO E. coli irrigation screening class.
Toilet/non-potable and drinking-water outputs are conservative rule screens,
not ML suitability predictions.
"""
import math
from pathlib import Path

import joblib

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "greywater_model.pkl"
NUMERIC_FIELDS = [
    "ph", "conductivity_us_cm", "turbidity_fnu", "tss_mg_l", "tn_mg_l",
    "nh4_4_mg_l", "no23_n_mg_l", "tp_mg_l", "disp_mg_l", "bod7_mg_l",
    "cod_mg_l", "toc_mg_l", "doc_mg_l", "na_mg_l", "cl_mg_l",
    "surfactants_mg_l", "e_coli_cfu_100_ml", "enterococci_cfu_100_ml",
]
MODEL_FEATURES = ["e_coli_cfu_100_ml"]


def predict_greywater(sample):
    """Return an irrigation E. coli screen plus cautious non-potable/drinking screens.

    The trained model requires only e_coli_cfu_100_ml. Other numeric fields are
    optional and are used only to produce the separate non-potable/laundry screens.
    """
    if not isinstance(sample, dict):
        raise ValueError("sample must be a dictionary of field names and values.")
    values = {}
    for name in NUMERIC_FIELDS:
        if sample.get(name) in (None, ""):
            values[name] = None
            continue
        try:
            values[name] = float(sample[name])
        except (TypeError, ValueError):
            raise ValueError(f"Input {name} must be numeric.") from None
    if any(value is not None and not math.isfinite(value) for value in values.values()):
        raise ValueError("Numeric inputs must be finite values.")
    ecoli = values["e_coli_cfu_100_ml"]
    if ecoli is not None and ecoli < 0:
        raise ValueError("e_coli_cfu_100_ml cannot be negative.")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}. Run train_greywater_model.py first.")
    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "predict") or getattr(model, "n_features_in_", None) != 1:
        raise ValueError("Pickle is not the expected one-feature scikit-learn classifier.")
    irrigation = (
        str(model.predict([[ecoli]])[0]) if ecoli is not None else
        "Not_assessable_missing_E_coli_measurement"
    )

    failed = []
    checks = [
        ("pH", "ph", lambda x: 6.5 <= x <= 8.5),
        ("BOD7_proxy", "bod7_mg_l", lambda x: x <= 20),
        ("COD", "cod_mg_l", lambda x: x <= 100),
        ("Sodium", "na_mg_l", lambda x: x <= 75),
        ("TSS", "tss_mg_l", lambda x: x <= 20),
        ("Chloride", "cl_mg_l", lambda x: x <= 100),
        ("EC", "conductivity_us_cm", lambda x: x <= 750),
        ("Total_Nitrogen", "tn_mg_l", lambda x: x <= 20),
        ("Ammoniacal_Nitrogen", "nh4_4_mg_l", lambda x: x <= 5),
        ("Nitrate_Nitrogen", "no23_n_mg_l", lambda x: x <= 10),
        ("Total_Phosphorus", "tp_mg_l", lambda x: x <= 5),
        ("Surfactants_proxy_for_MBAS", "surfactants_mg_l", lambda x: x <= 0.2),
    ]
    failed = []
    toilet_missing = ["TDS", "SAR", "RSC", "hardness", "faecal_coliform",
                      "fluoride", "boron", "sulphate", "heavy_metals"]
    for label, field, passes in checks:
        if values[field] is None:
            toilet_missing.append(field)
        elif not passes(values[field]):
            failed.append(label)
    if ecoli is None:
        toilet_missing.append("e_coli_cfu_100_ml")
    elif ecoli > 0:
        failed.append("E_coli_detected")
    toilet_status = (
        "Fails_one_or_more_measured_nonpotable_screen_limits" if failed else
        "Not_assessable_missing_required_limits_and_toilet_specific_validation"
    )
    drinking_status = (
        "Not_assessable_missing_E_coli" if ecoli is None else
        "Fails_WHO_E_coli_drinking_water_screen" if ecoli > 0 else
        "E_coli_not_detected_but_full_drinking_assessment_missing"
    )
    drinking_message = (
        "Drinking suitability cannot be assessed because the E. coli measurement is missing; do not treat this sample as potable."
        if ecoli is None else
        "This water sample is not suitable for drinking purpose"
        if ecoli > 0 else
        "E. coli was not detected, but the full drinking-water assessment is missing; do not treat this sample as potable."
    )
    laundry_failed = []
    laundry_missing = [
        "BOD5 method (only BOD7 proxy available)", "treatment/disinfection verification",
        "laundry-system certification/approval", "laundry source/chemical controls", "local requirements",
    ]
    for label, field in [("BOD7_conservative_proxy_for_BOD5", "bod7_mg_l"), ("TSS", "tss_mg_l")]:
        if values[field] is None:
            laundry_missing.append(field)
        elif values[field] > 10:
            laundry_failed.append(label)
    if ecoli is None:
        laundry_missing.append("e_coli_cfu_100_ml")
    elif ecoli > 10:
        laundry_failed.append("E_coli")
    if laundry_failed:
        laundry_status = "Fails_one_or_more_available_laundry_screen_limits"
    elif any(values[field] is None for field in ("bod7_mg_l", "tss_mg_l", "e_coli_cfu_100_ml")):
        laundry_status = "Not_assessable_missing_laundry_measurements"
    else:
        laundry_status = "Passes_available_laundry_screen_only_full_validation_required"
    return {
        "prediction": irrigation,
        "message": "Screening results generated; interpret with the included scope and warnings.",
        "required_ml_features": MODEL_FEATURES,
        "irrigation_screen": irrigation,
        "irrigation_scope": "WHO E. coli screen only; helminth eggs and other controls were not assessed.",
        "toilet_flushing_screen": toilet_status,
        "toilet_screen_failed_parameters": failed,
        "toilet_screen_missing_parameters": toilet_missing,
        "laundry_reuse_screen": laundry_status,
        "laundry_screen_failed_parameters": laundry_failed,
        "laundry_screen_missing_parameters": laundry_missing,
        "drinking_water_screen": drinking_status,
        "drinking_water_message": drinking_message,
        "warning": "These outputs are screening results, not safety or reuse approvals. Never treat a result as proof water is potable.",
    }
