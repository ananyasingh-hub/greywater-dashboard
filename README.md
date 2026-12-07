# Greywater Management System

A Streamlit application for entering greywater laboratory measurements and viewing the supplied screening outputs.

## Project structure

```text
greywater_management_project/
├── app.py
├── greywater_prediction.py
├── greywater_model.pkl
├── requirements.txt
└── README.md
```

## Run locally

Use a Python environment compatible with the pinned scikit-learn and NumPy versions. The model pickle was produced with scikit-learn 1.9.1, so keep that version aligned when loading it.

```bash
python -m venv .venv
```

Activate the environment, then run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`).

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository for this project.
2. Upload `app.py`, `greywater_prediction.py`, `greywater_model.pkl`, `requirements.txt`, and `README.md` to the repository root.
3. In Streamlit Community Cloud, create an app from that repository.
4. Set the main file path to `app.py` and deploy.

## What the outputs mean

- **Irrigation:** the trained model predicts an E. coli irrigation screening class. Its only model feature is `e_coli_cfu_100_ml`.
- **Toilet flushing:** a separate conservative rule screen based on the available thresholds and required missing checks.
- **Laundry reuse:** a separate rule screen using the available BOD7 proxy, TSS, and E. coli checks, while listing missing validations.
- **Drinking water:** a conservative E. coli screen only. It is not a complete drinking-water assessment and must never be treated as potable-water approval.

These are screening results, not safety or reuse approvals. A complete assessment requires suitable sampling, laboratory testing, treatment verification, and applicable local/regulatory review.
