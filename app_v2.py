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
    st.title("Predictions")
    st.write(
        "Four separate outputs are shown for the most recently "
        "submitted sample."
    )

    st.divider()

    results = st.session_state.get("prediction_results")

    if "sample_id" in st.session_state:
        st.subheader("Reuse screening results")
        st.caption(
            f"Sample: {st.session_state['sample_id']} · "
            f"Source: {st.session_state.get('water_source', 'Not available')}"
        )

    if results:
        irrigation = str(results.get("irrigation_screen", ""))
        toilet = str(results.get("toilet_flushing_screen", ""))
        laundry = str(results.get("laundry_reuse_screen", ""))
        drinking = str(results.get("drinking_water_screen", ""))

        # Irrigation result
        if "not_assessable" in irrigation.lower():
            irrigation_status = "NOT ASSESSABLE"
            irrigation_color = "warning"
            irrigation_message = (
                "The E. coli measurement is missing. "
                "An irrigation screening result cannot be generated."
            )
        elif "unrestricted" in irrigation.lower():
            irrigation_status = "PASS"
            irrigation_color = "success"
            irrigation_message = (
                "Passes the model's E. coli screening value for "
                "unrestricted irrigation. Other irrigation safety "
                "factors were not assessed."
            )
        elif "restricted" in irrigation.lower():
            irrigation_status = "DOES NOT PASS"
            irrigation_color = "error"
            irrigation_message = (
                "The sample does not meet the model's unrestricted "
                "irrigation screening criterion."
            )
        else:
            irrigation_status = "REVIEW"
            irrigation_color = "warning"
            irrigation_message = (
                f"Model result: {irrigation.replace('_', ' ')}. "
                "Further interpretation is required."
            )

        # Toilet flushing result
        toilet_failed = results.get(
            "toilet_screen_failed_parameters", []
        )
        toilet_missing = results.get(
            "toilet_screen_missing_parameters", []
        )

        if toilet_failed:
            toilet_status = "DOES NOT PASS"
            toilet_color = "error"
            toilet_message = (
                "Failed checks: "
                + ", ".join(toilet_failed).replace("_", " ")
                + "."
            )
        else:
            toilet_status = "NOT ASSESSABLE"
            toilet_color = "warning"
            toilet_message = (
                "No measured limits have failed, but required "
                "measurements and toilet-specific validation are missing."
            )

        # Laundry result
        laundry_failed = results.get(
            "laundry_screen_failed_parameters", []
        )

        if laundry_failed:
            laundry_status = "DOES NOT PASS"
            laundry_color = "error"
            laundry_message = (
                "The following laundry screening checks failed: "
                + ", ".join(laundry_failed).replace("_", " ")
                + "."
            )
        elif "not_assessable" in laundry.lower():
            laundry_status = "NOT ASSESSABLE"
            laundry_color = "warning"
            laundry_message = (
                "Required measurements are missing. "
                "Laundry screening cannot be completed."
            )
        else:
            laundry_status = "PASSES AVAILABLE CHECKS"
            laundry_color = "success"
            laundry_message = (
                "The available laundry screening values are within "
                "the specified limits. Full suitability is not confirmed "
                "because treatment, testing method, approval and local "
                "requirements were not verified."
            )

        # Drinking water result
        if "fails" in drinking.lower():
            drinking_status = "DOES NOT PASS"
            drinking_color = "error"
            drinking_message = (
                "E. coli was detected. The sample fails the "
                "drinking-water E. coli screening."
            )
        else:
            drinking_status = "NOT ASSESSABLE"
            drinking_color = "warning"
            drinking_message = (
                "The full drinking-water assessment is incomplete. "
                "Do not treat this sample as safe to drink."
            )

        # Result card design
        def result_card(title, status, message, color):
            with st.container(border=True):
                if color == "success":
                    st.success(status)
                elif color == "error":
                    st.error(status)
                else:
                    st.warning(status)

                st.subheader(title)
                st.write(message)

        col1, col2 = st.columns(2)

        with col1:
            result_card(
                "Irrigation",
                irrigation_status,
                irrigation_message,
                irrigation_color
            )

        with col2:
            result_card(
                "Toilet flushing",
                toilet_status,
                toilet_message,
                toilet_color
            )

        col3, col4 = st.columns(2)

        with col3:
            result_card(
                "Laundry",
                laundry_status,
                laundry_message,
                laundry_color
            )

        with col4:
            result_card(
                "Drinking water",
                drinking_status,
                drinking_message,
                drinking_color
            )

        st.divider()

        st.warning(
            "These are preliminary screening results, not approvals "
            "for reuse or proof of safety. The irrigation ML model "
            "checks E. coli only. Other required parameters and "
            "applicable standards must be assessed separately."
        )

    else:
        st.info(
            "No prediction results are available yet. "
            "Submit a sample on the Water Quality Input page first."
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
