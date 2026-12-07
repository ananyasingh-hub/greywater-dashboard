from __future__ import annotations

import json
from datetime import datetime

import streamlit as st

from greywater_prediction import NUMERIC_FIELDS, predict_greywater

st.set_page_config(
    page_title="Greywater Management System",
    page_icon="💧",
    layout="wide",
)

FIELD_GROUPS = {
    "Basic water characteristics": [
        ("ph", "pH", "pH"),
        ("conductivity_us_cm", "Electrical conductivity", "µS/cm"),
        ("turbidity_fnu", "Turbidity", "FNU"),
        ("tss_mg_l", "Total suspended solids (TSS)", "mg/L"),
    ],
    "Nutrients and organic matter": [
        ("tn_mg_l", "Total nitrogen", "mg/L"),
        ("nh4_4_mg_l", "Ammoniacal nitrogen", "mg/L"),
        ("no23_n_mg_l", "Nitrate + nitrite nitrogen", "mg/L"),
        ("tp_mg_l", "Total phosphorus", "mg/L"),
        ("disp_mg_l", "Dissolved inorganic phosphorus", "mg/L"),
        ("bod7_mg_l", "BOD7", "mg/L"),
        ("cod_mg_l", "Chemical oxygen demand (COD)", "mg/L"),
        ("toc_mg_l", "Total organic carbon (TOC)", "mg/L"),
        ("doc_mg_l", "Dissolved organic carbon (DOC)", "mg/L"),
    ],
    "Salts and household chemicals": [
        ("na_mg_l", "Sodium", "mg/L"),
        ("cl_mg_l", "Chloride", "mg/L"),
        ("surfactants_mg_l", "Surfactants", "mg/L"),
    ],
    "Microbiological measurements": [
        ("e_coli_cfu_100_ml", "E. coli", "CFU/100 mL"),
        ("enterococci_cfu_100_ml", "Enterococci", "CFU/100 mL"),
    ],
}

DISPLAY_NAMES = {
    "WHO_unrestricted_irrigation_Ecoli_screen": "WHO unrestricted irrigation E. coli screen",
    "WHO_restricted_irrigation_Ecoli_screen": "WHO restricted irrigation E. coli screen",
    "Above_WHO_restricted_irrigation_Ecoli_value": "Above WHO restricted irrigation E. coli value",
    "Not_assessable_missing_E_coli_measurement": "Not assessable — E. coli measurement missing",
}


def readable(value: str) -> str:
    return DISPLAY_NAMES.get(value, value.replace("_", " ").capitalize())


def show_list(title: str, values: list[str]) -> None:
    st.markdown(f"**{title}**")
    if values:
        for item in values:
            st.write(f"- {item.replace('_', ' ')}")
    else:
        st.write("None reported by this screen.")


st.title("💧 Greywater Management System")
st.caption("Water-quality screening dashboard · Enter laboratory measurements to generate screening results")

with st.container(border=True):
    st.subheader("About this tool")
    st.write(
        "Enter the measurements available for a greywater sample. Leave unavailable values blank. "
        "The application runs the supplied E. coli classification model and separate rule-based screens."
    )
    st.warning(
        "This is a preliminary screening tool, not a laboratory, public-health, engineering, "
        "or regulatory approval. A passing screen does not prove water is safe for any use. "
        "The drinking-water result must never be interpreted as permission to drink the sample."
    )

st.header("1. Enter sample measurements")
st.caption("All measurements are optional at input. Some results will be marked not assessable when required values are missing.")

with st.form("greywater_sample_form"):
    sample: dict[str, str | None] = {}
    for group_name, fields in FIELD_GROUPS.items():
        st.subheader(group_name)
        cols = st.columns(2)
        for index, (key, label, unit) in enumerate(fields):
            with cols[index % 2]:
                sample[key] = st.text_input(
                    f"{label} ({unit})",
                    placeholder="Leave blank if unavailable",
                    key=f"input_{key}",
                    help=f"Enter the measured {label} value. Use a number only.",
                )
    submitted = st.form_submit_button("Analyse greywater sample", type="primary", use_container_width=True)

if submitted:
    try:
        result = predict_greywater(sample)
        st.session_state["latest_greywater_result"] = {
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "inputs": sample,
            "results": result,
        }
    except (ValueError, FileNotFoundError, ImportError) as exc:
        st.error(f"Could not analyse this sample: {exc}")
    except Exception as exc:
        st.error(f"Unexpected prediction error: {exc}")
        st.exception(exc)

record = st.session_state.get("latest_greywater_result")
if record:
    result = record["results"]
    st.divider()
    st.header("2. Screening results")
    st.caption(f"Analysis generated: {record['created_at']}")

    st.subheader("Irrigation — E. coli model output")
    st.info(readable(result["irrigation_screen"]))
    st.caption(result["irrigation_scope"])

    st.subheader("Other reuse screens")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Toilet flushing")
        status = result["toilet_flushing_screen"]
        if status.startswith("Fails"):
            st.error(readable(status))
        else:
            st.warning(readable(status))
        show_list("Failed measured checks", result["toilet_screen_failed_parameters"])
        show_list("Missing measurements / validations", result["toilet_screen_missing_parameters"])
    with right:
        st.markdown("#### Laundry reuse")
        status = result["laundry_reuse_screen"]
        if status.startswith("Fails"):
            st.error(readable(status))
        elif status.startswith("Passes"):
            st.success(readable(status))
        else:
            st.warning(readable(status))
        show_list("Failed available checks", result["laundry_screen_failed_parameters"])
        show_list("Missing measurements / validations", result["laundry_screen_missing_parameters"])

    st.subheader("Drinking-water screen")
    drinking = result["drinking_water_screen"]
    if drinking.startswith("Fails"):
        st.error(readable(drinking))
    else:
        st.warning(readable(drinking))
    st.write(result["drinking_water_message"])

    st.error(result["warning"])
    export_data = {
        "generated_at": record["created_at"],
        "inputs": record["inputs"],
        "results": result,
    }
    st.download_button(
        "Download this analysis (JSON)",
        data=json.dumps(export_data, indent=2),
        file_name="greywater_analysis.json",
        mime="application/json",
        use_container_width=True,
    )

st.divider()
st.caption(
    "Model scope: the trained classifier uses E. coli concentration as its only feature. "
    "Toilet-flushing and laundry outputs are rule-based screens; drinking-water output is a conservative E. coli screen. "
    "Do not use this application as a substitute for complete testing and expert assessment."
)
