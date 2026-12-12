import streamlit as st
import pandas as pd
import re
from pathlib import Path
from greywater_prediction import predict_greywater

st.set_page_config(
    page_title="Greywater Management System",
    page_icon="💧",
    layout="wide"
)

# ---------------- DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background-color: #F3F8FC;
}
h1, h2, h3 {
    color: #123B5D;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #DCE8F0;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    file_path = Path(__file__).parent / "greywater_ml_features.csv"

    if file_path.exists():
        return pd.read_csv(file_path)

    return None


df = load_data()

# ---------------- SIDEBAR ----------------
st.sidebar.title("💧 Greywater System")
st.sidebar.caption("Water Quality & Reuse Monitoring")

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Water Quality Input", "Predictions", "Analytics", "About"]
)

# ---------------- HOME ----------------
if page == "Home":
    st.title("💧 Greywater Management System")
    st.subheader("Smart Water Quality Monitoring & Reuse")

    st.success(
        "A greywater monitoring and assessment tool "
        "designed for water inspectors and monitoring personnel."
    )

    st.write("""
    Welcome to the Greywater Management Dashboard!

    This system assists water inspectors and monitoring
    personnel in analysing greywater quality using
    machine learning and assessing its potential suitability
    for different reuse purposes.
    """)

    st.divider()
    st.header("Our Project Objectives")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(
            "💧 **Water Quality Analysis**\n\n"
            "Study important greywater quality parameters."
        )

    with col2:
        st.info(
            "🤖 **Machine Learning**\n\n"
            "Predict water quality categories using ML."
        )

    with col3:
        st.info(
            "♻️ **Reuse Assessment**\n\n"
            "Evaluate potential suitability for reuse."
        )

    st.divider()
    st.header("How the System Works")

    st.markdown("""
    **Step 1 — Input:** Enter greywater sample information
    and quality measurements.

    **Step 2 — Analysis:** Examine the water-quality data.

    **Step 3 — Prediction:** Generate water-quality
    category predictions using machine learning.

    **Step 4 — Assessment:** Evaluate potential reuse suitability.
    """)

    st.divider()
    st.caption(
        "Greywater Management System | Machine Learning "
        "Based Water Quality Analysis"
    )

# ---------------- INPUT ----------------
elif page == "Water Quality Input":
    st.title("Water Quality Input")
    st.write("Enter sample information and available laboratory measurements.")

    with st.form("water_quality_form"):
        sample_id = st.text_input(
            "Sample ID",
            placeholder="GW-001",
            help="Format: GW- followed by 3 digits (e.g., GW-001)."
        )

        water_source = st.selectbox(
            "Water Source",
            [
                "Select source",
                "Bathroom",
                "Laundry",
                "Kitchen",
                "Mixed greywater"
            ]
        )

        st.divider()
        st.subheader("Water Quality Measurements")
        st.caption(
            "Enter available laboratory measurements. "
            "Leave unavailable measurements blank."
        )

        measurement_fields = [
            ("pH", "ph"),
            ("Electrical Conductivity (µS/cm)", "conductivity_us_cm"),
            ("Turbidity (FNU)", "turbidity_fnu"),
            ("Total Suspended Solids (mg/L)", "tss_mg_l"),
            ("Total Nitrogen (mg/L)", "tn_mg_l"),
            ("Ammoniacal Nitrogen (mg/L)", "nh4_4_mg_l"),
            ("Nitrate Nitrogen (mg/L)", "no23_n_mg_l"),
            ("Total Phosphorus (mg/L)", "tp_mg_l"),
            ("DISP (mg/L)", "disp_mg_l"),
            ("BOD7 (mg/L)", "bod7_mg_l"),
            ("COD (mg/L)", "cod_mg_l"),
            ("TOC (mg/L)", "toc_mg_l"),
            ("DOC (mg/L)", "doc_mg_l"),
            ("Sodium (mg/L)", "na_mg_l"),
            ("Chloride (mg/L)", "cl_mg_l"),
            ("Surfactants (mg/L)", "surfactants_mg_l"),
            ("E. coli (CFU/100 mL)", "e_coli_cfu_100_ml"),
            ("Enterococci (CFU/100 mL)", "enterococci_cfu_100_ml")
        ]

        measurements = {}
        for label, field in measurement_fields:
            measurements[field] = st.text_input(
                label,
                placeholder="Enter measurement or leave blank",
                key=f"input_{field}"
            )

        submitted = st.form_submit_button("Submit Sample")

    if submitted:
        clean_sample_id = sample_id.strip()

        if not clean_sample_id:
            st.error("Please enter a Sample ID.")
        elif not re.fullmatch(r"GW-\d{3}", clean_sample_id):
            st.error("Invalid Sample ID. Use the format GW-001.")
        elif water_source == "Select source":
            st.error("Please select a Water Source.")
        else:
            # Convert empty measurement fields to None.
            sample = {
                field: value.strip() if value.strip() else None
                for field, value in measurements.items()
            }

            # Clear old results before processing this new sample.
            st.session_state.pop("prediction_results", None)
            st.session_state["sample_id"] = clean_sample_id
            st.session_state["water_source"] = water_source
            st.session_state["sample_measurements"] = sample

            try:
                results = predict_greywater(sample)
                st.session_state["prediction_results"] = results
                st.success("Sample submitted and screening results generated.")
                st.write("**Sample ID:**", clean_sample_id)
                st.write("**Water Source:**", water_source)
            except Exception as error:
                st.error(f"Prediction could not be generated: {error}")
                st.info(
                    "The sample information was saved in this session, "
                    "but no prediction results are available."
                )

# ---------------- PREDICTIONS ----------------
elif page == "Predictions":
    st.title("Machine Learning Predictions")
    st.write(
        "View the model classification and rule-based screening results "
        "for the submitted greywater sample."
    )
    st.divider()

    results = st.session_state.get("prediction_results")

    if "sample_id" in st.session_state:
        st.subheader("Current Sample")
        st.write("**Sample ID:**", st.session_state["sample_id"])
        st.write("**Water Source:**", st.session_state["water_source"])
    else:
        st.info("No sample has been submitted yet. Go to Water Quality Input first.")

    if results:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("💧 Water Quality Category")
            st.markdown("**ML Model Classification — Irrigation E. coli Screen**")

            irrigation_result = str(results.get("irrigation_screen", "Not available"))
            st.write(irrigation_result.replace("_", " "))

            st.caption("The trained model uses the E. coli measurement only.")
            st.write(results.get("irrigation_scope", "Model scope information is unavailable."))

        with col2:
            st.subheader("♻️ Reuse Suitability")

            st.markdown("**Toilet Flushing — Rule-based Screen**")
            toilet_result = str(results.get("toilet_flushing_screen", "Not available"))
            st.write(toilet_result.replace("_", " "))

            failed_parameters = results.get("toilet_screen_failed_parameters", [])
            if failed_parameters:
                st.write("Failed checks:", ", ".join(failed_parameters))

            st.markdown("**Laundry Reuse — Rule-based Screen**")
            laundry_result = str(results.get("laundry_reuse_screen", "Not available"))
            st.write(laundry_result.replace("_", " "))

            st.markdown("**Drinking Water Screen**")
            drinking_result = str(results.get("drinking_water_screen", "Not available"))
            st.write(drinking_result.replace("_", " "))
            st.warning(results.get(
                "drinking_water_message",
                "This screening result does not establish that water is safe to drink."
            ))

        st.divider()
        st.warning(
            "These are screening outputs, not approvals for reuse or proof of safety. "
            "The irrigation model checks E. coli only; other required parameters "
            "and applicable standards must be assessed separately."
        )
    else:
        st.info(
            "No prediction results are available yet. Submit a valid sample "
            "on the Water Quality Input page. An E. coli measurement is needed "
            "for the model to produce an irrigation classification."
        )

# ---------------- ANALYTICS ----------------
elif page == "Analytics":
    st.title("📊 Water Quality Analytics")
    st.write("Explore the greywater dataset.")

    if df is None:
        st.error(
            "Dataset not found. Check that "
            "greywater_ml_features.csv is in the repository root."
        )
    else:
        st.success("Dataset loaded successfully!")

        total_rows = len(df)
        total_columns = len(df.columns)
        numeric_columns = df.select_dtypes(include="number").columns.tolist()

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", total_rows)
        col2.metric("Total Parameters", total_columns)
        col3.metric("Numerical Parameters", len(numeric_columns))

        st.divider()
        st.subheader("Missing Values")
        missing = df.isnull().sum()
        missing = missing[missing > 0]

        if missing.empty:
            st.success("No missing values found.")
        else:
            st.bar_chart(missing)

        st.divider()
        st.subheader("Parameter Distribution")

        if numeric_columns:
            selected_column = st.selectbox(
                "Choose a water-quality parameter",
                numeric_columns
            )

            values = pd.to_numeric(
                df[selected_column], errors="coerce"
            ).dropna()

            if len(values) > 0:
                st.write(f"Distribution of {selected_column}")

                if values.nunique() > 1:
                    bins = pd.cut(values, bins=10)
                    distribution = bins.value_counts().sort_index()
                    distribution.index = distribution.index.astype(str)
                    st.bar_chart(distribution)
                else:
                    st.info("This parameter has only one distinct value.")

                st.subheader("Statistical Summary")
                st.dataframe(
                    values.describe().to_frame("Value"),
                    use_container_width=True
                )
            else:
                st.warning("No numerical values available for this parameter.")
        else:
            st.warning("No numerical columns were found in the dataset.")

# ---------------- ABOUT ----------------
elif page == "About":
    st.title("About the Project")
    st.subheader("Greywater Management System")

    st.write("""
    Greywater is wastewater generated from sources such as
    bathrooms, laundry and wash basins.

    This academic project explores the use of machine learning
    to analyse greywater quality and assess its potential for reuse.
    """)

    st.subheader("Project Objectives")
    st.markdown("""
    - Monitor greywater quality.
    - Classify water quality using machine learning.
    - Assess suitability for reuse.
    - Support better water management decisions.
    """)

    st.divider()
    st.caption("Developed as an academic group project.")
