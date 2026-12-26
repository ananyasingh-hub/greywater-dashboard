import re
from pathlib import Path

import pandas as pd
import streamlit as st

from greywater_prediction import FIELD_CONFIG, NUMERIC_FIELDS, predict_greywater

st.set_page_config(
    page_title="Greywater Management System",
    page_icon="💧",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #F3F8FC; }
    h1, h2, h3 { color: #123B5D; }
    [data-testid="stMetric"] {
        background-color: white; padding: 16px; border-radius: 12px;
        border: 1px solid #DCE8F0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    file_path = Path(__file__).parent / "greywater_ml_features.csv"
    if file_path.exists():
        return pd.read_csv(file_path)
    return None


df = load_data()

# Synthetic presets are provided only to test dashboard behaviour.
DEMO_PROFILES = {
    "Lower-load example (synthetic)": {
        "sample_id": "GW-001", "water_source": "Bathroom",
        "ph": 7.2, "conductivity_us_cm": 420, "turbidity_fnu": 4,
        "tss_mg_l": 8, "tn_mg_l": 8, "nh4_4_mg_l": 2,
        "no23_n_mg_l": 3, "tp_mg_l": 1.5, "disp_mg_l": 0.3,
        "bod7_mg_l": 6, "cod_mg_l": 35, "toc_mg_l": 8, "doc_mg_l": 5,
        "na_mg_l": 35, "cl_mg_l": 45, "surfactants_mg_l": 0.08,
        "e_coli_cfu_100_ml": 0, "enterococci_cfu_100_ml": 0,
    },
    "Mixed-load example (synthetic)": {
        "sample_id": "GW-002", "water_source": "Mixed greywater",
        "ph": 7.8, "conductivity_us_cm": 680, "turbidity_fnu": 12,
        "tss_mg_l": 6, "tn_mg_l": 16, "nh4_4_mg_l": 4,
        "no23_n_mg_l": 8, "tp_mg_l": 3, "disp_mg_l": 0.7,
        "bod7_mg_l": 8, "cod_mg_l": 85, "toc_mg_l": 20, "doc_mg_l": 12,
        "na_mg_l": 65, "cl_mg_l": 90, "surfactants_mg_l": 0.15,
        "e_coli_cfu_100_ml": 500, "enterococci_cfu_100_ml": 120,
    },
    "Higher-load example (synthetic)": {
        "sample_id": "GW-003", "water_source": "Kitchen",
        "ph": 5.4, "conductivity_us_cm": 1250, "turbidity_fnu": 65,
        "tss_mg_l": 45, "tn_mg_l": 35, "nh4_4_mg_l": 12,
        "no23_n_mg_l": 15, "tp_mg_l": 9, "disp_mg_l": 2.2,
        "bod7_mg_l": 38, "cod_mg_l": 180, "toc_mg_l": 45, "doc_mg_l": 30,
        "na_mg_l": 110, "cl_mg_l": 190, "surfactants_mg_l": 0.65,
        "e_coli_cfu_100_ml": 10000, "enterococci_cfu_100_ml": 2000,
    },
}

st.sidebar.title("💧 Greywater System")
st.sidebar.caption("Water Quality & Reuse Monitoring")
page = st.sidebar.radio(
    "Navigation", ["Home", "Water Quality Input", "Predictions", "Analytics", "About"]
)


if page == "Home":
    st.title("💧 Greywater Management System")
    st.subheader("Water-quality monitoring and reuse screening")
    st.success("Enter laboratory measurements, review model output, and inspect configured screening checks.")

    col1, col2, col3 = st.columns(3)
    col1.info("**1. Record a sample**\n\nEnter the sample ID, source, and available laboratory measurements.")
    col2.info("**2. Run analysis**\n\nThe saved ML classifier screens E. coli; separate rules inspect other parameters.")
    col3.info("**3. Review results**\n\nInspect failed checks, missing measurements, and the limits applied.")

    st.divider()
    st.subheader("Important model scope")
    st.write(
        "The currently committed classifier accepts E. coli concentration as its only ML input. "
        "Other measurements affect the rule-based screening panels, not the ML class. "
        "A genuinely multi-feature ML model requires a validated labelled dataset and retraining."
    )
    st.warning(
        "This is an academic demonstration tool. Its outputs do not certify that water is safe "
        "for irrigation, toilet flushing, laundry, or drinking."
    )


elif page == "Water Quality Input":
    st.title("Water Quality Input")
    st.write("Enter a sample and the measurements available from your laboratory report.")
    st.caption("Leave a field blank when that measurement was not taken. Do not enter an estimated value as a laboratory result.")

    # Initialise widget state before creating the input widgets. This also lets
    # the preset button load example values without overwriting active widgets.
    st.session_state.setdefault("sample_id_input", "")
    st.session_state.setdefault("source_input", "Select source")
    for field in NUMERIC_FIELDS:
        st.session_state.setdefault(f"input_{field}", "")

    st.subheader("Optional synthetic test profiles")
    profile_name = st.selectbox("Choose a demonstration profile", ["Do not load a preset", *DEMO_PROFILES.keys()])
    if st.button("Load demonstration values", disabled=profile_name == "Do not load a preset"):
        profile = DEMO_PROFILES[profile_name]
        st.session_state["sample_id_input"] = profile["sample_id"]
        st.session_state["source_input"] = profile["water_source"]
        for field in NUMERIC_FIELDS:
            st.session_state[f"input_{field}"] = str(profile[field])
        st.rerun()

    st.info("Demonstration profiles are synthetic and must not be presented as real collected or laboratory data.")
    st.divider()

    with st.form("water_quality_form", clear_on_submit=False):
        sample_id = st.text_input(
            "Sample ID", key="sample_id_input", placeholder="GW-001",
            help="Use the format GW- followed by three digits, such as GW-001.",
        )
        water_source = st.selectbox(
            "Water source", ["Select source", "Bathroom", "Laundry", "Kitchen", "Mixed greywater"],
            key="source_input",
        )

        st.markdown("#### Physical parameters")
        p1, p2 = st.columns(2)
        physical = ["ph", "conductivity_us_cm", "turbidity_fnu", "tss_mg_l"]
        for index, field in enumerate(physical):
            target = p1 if index % 2 == 0 else p2
            config = FIELD_CONFIG[field]
            with target:
                st.text_input(
                    f"{config['label']} ({config['unit']})" if config["unit"] else config["label"],
                    key=f"input_{field}", placeholder="Enter measured value", help=config["help"],
                )

        st.markdown("#### Chemical parameters")
        chemical = [
            "tn_mg_l", "nh4_4_mg_l", "no23_n_mg_l", "tp_mg_l", "disp_mg_l",
            "bod7_mg_l", "cod_mg_l", "toc_mg_l", "doc_mg_l", "na_mg_l",
            "cl_mg_l", "surfactants_mg_l",
        ]
        chem_cols = st.columns(2)
        for index, field in enumerate(chemical):
            config = FIELD_CONFIG[field]
            with chem_cols[index % 2]:
                st.text_input(
                    f"{config['label']} ({config['unit']})",
                    key=f"input_{field}", placeholder="Enter measured value", help=config["help"],
                )

        st.markdown("#### Microbiological parameters")
        micro_cols = st.columns(2)
        for index, field in enumerate(["e_coli_cfu_100_ml", "enterococci_cfu_100_ml"]):
            config = FIELD_CONFIG[field]
            with micro_cols[index]:
                st.text_input(
                    f"{config['label']} ({config['unit']})",
                    key=f"input_{field}", placeholder="Enter measured value", help=config["help"],
                )

        submitted = st.form_submit_button("Save sample and run analysis", type="primary")

    if submitted:
        sample_id = sample_id.strip().upper()
        if not re.fullmatch(r"GW-\d{3}", sample_id):
            st.error("Invalid sample ID. Use the format GW-001.")
        elif water_source == "Select source":
            st.error("Please select a water source.")
        else:
            sample = {
                "sample_id": sample_id,
                "water_source": water_source,
                **{field: st.session_state.get(f"input_{field}", "") for field in NUMERIC_FIELDS},
            }
            try:
                # Validate the entered values before saving the sample.
                result = predict_greywater(sample)
                if result["provided_parameter_count"] == 0:
                    st.error("Enter at least one measured water-quality parameter before saving.")
                else:
                    st.session_state["current_sample"] = sample
                    st.session_state["current_result"] = result
                    st.success("Sample saved. Open the Predictions page to review the analysis.")
            except ValueError as exc:
                st.error(str(exc))

    if "current_sample" in st.session_state:
        st.divider()
        st.subheader("Saved sample")
        current = st.session_state["current_sample"]
        st.write(f"**Sample ID:** {current['sample_id']}  ")
        st.write(f"**Source:** {current['water_source']}")


elif page == "Predictions":
    st.title("Water Quality Analysis & Predictions")
    sample = st.session_state.get("current_sample")
    if not sample:
        st.info("No sample saved yet. Go to Water Quality Input and submit a sample first.")
    else:
        try:
            result = predict_greywater(sample)
            st.subheader(f"Sample {sample['sample_id']} — {sample['water_source']}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("E. coli ML irrigation screen", result["irrigation_screen"])
            m2.metric("Non-potable pre-screen", result["nonpotable_screen"])
            m3.metric("Non-potable checks within limits", f"{result['nonpotable_passed_count']}/{result['nonpotable_evaluated_count']} measured")
            m4.metric("Laundry checks within limits", f"{result['laundry_passed_count']}/{result['laundry_evaluated_count']} measured")

            st.caption(result["irrigation_scope"])
            if result["model_status"] != "Prediction generated":
                st.warning(f"ML model status: {result['model_status']}")
            st.divider()

            left, right = st.columns(2)
            with left:
                st.subheader("Non-potable reuse checks")
                st.dataframe(pd.DataFrame(result["nonpotable_checks"]), hide_index=True, use_container_width=True)
                if result["nonpotable_failed_parameters"]:
                    st.error("Outside configured limits: " + ", ".join(result["nonpotable_failed_parameters"]))
                if result["nonpotable_missing_parameters"]:
                    st.info("Measurements missing: " + ", ".join(result["nonpotable_missing_parameters"]))
            with right:
                st.subheader("Laundry reuse checks")
                st.dataframe(pd.DataFrame(result["laundry_checks"]), hide_index=True, use_container_width=True)
                if result["laundry_screen_failed_parameters"]:
                    st.error("Outside configured limits: " + ", ".join(result["laundry_screen_failed_parameters"]))
                if result["laundry_screen_missing_parameters"]:
                    st.info("Measurements missing: " + ", ".join(result["laundry_screen_missing_parameters"]))

            st.divider()
            st.subheader("Drinking-water screen")
            st.write(result["drinking_water_screen"])
            st.info(result["drinking_water_message"])
            st.warning(result["warning"])
        except (ValueError, OSError, ImportError) as exc:
            st.error(f"Unable to analyse this sample: {exc}")


elif page == "Analytics":
    st.title("📊 Water Quality Analytics")
    st.write("Explore the project's reference dataset.")
    if df is None:
        st.error("Dataset not found. Keep greywater_ml_features.csv in the repository root.")
    else:
        numeric_columns = df.select_dtypes(include="number").columns.tolist()
        c1, c2, c3 = st.columns(3)
        c1.metric("Total records", len(df))
        c2.metric("Total columns", len(df.columns))
        c3.metric("Numerical parameters", len(numeric_columns))

        st.divider()
        st.subheader("Missing values")
        missing = df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        if missing.empty:
            st.success("No missing values found in the loaded dataset.")
        else:
            st.bar_chart(missing)

        st.divider()
        st.subheader("Parameter distribution")
        if numeric_columns:
            selected_column = st.selectbox("Choose a numerical parameter", numeric_columns)
            values = pd.to_numeric(df[selected_column], errors="coerce").dropna()
            if not values.empty:
                st.write(f"Distribution of **{selected_column}**")
                st.bar_chart(values.value_counts().sort_index())
                st.subheader("Statistical summary")
                st.dataframe(values.describe().to_frame("Value"), use_container_width=True)
            else:
                st.info("No numeric observations are available for this column.")
        else:
            st.info("No numerical columns were found in the dataset.")


elif page == "About":
    st.title("About the Project")
    st.write(
        "This academic dashboard explores greywater monitoring and possible reuse screening "
        "for water from bathrooms, laundry, kitchens, and mixed sources."
    )
    st.subheader("How the analysis is separated")
    st.markdown(
        "- **ML output:** the repository's existing saved classifier uses E. coli concentration only.\n"
        "- **Rule-based screens:** other entered measurements are checked against the project's configured demonstration cut-offs.\n"
        "- **Reference analytics:** charts describe the CSV dataset, not the latest submitted sample."
    )
    st.warning(
        "The current classifier has not been retrained on multiple water-quality features. "
        "Do not describe the rule-based screens as ML predictions or as official reuse certification."
    )
    st.caption("Greywater Management System | Academic demonstration")
