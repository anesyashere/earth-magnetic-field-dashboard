# GEOMAG ANALYTICS — V15

Streamlit deployment package for the FYP 2 project *Data-Driven Modelling of Earth Magnetic Field Prediction*.

## Research configuration retained from V15
- Main research stations: ABG, HYB, GAN
- Additional stations detected from the original SuperMAG upload: GUA, PHU
- Models: Ridge Regression, XGBoost, LSTM, Persistence
- Metrics: MAE, MSE, RMSE
- Sampling: one-minute SuperMAG observations
- Forecast evaluation: selected UTC day, chronological 80/20 split, common timestamps across models

## Included dataset
`data/original_supermag_20240508_20240514.xlsx` is the uploaded original SuperMAG workbook.
The `dataset_library/` directory contains processed station files generated using the same forward-difference processing function in V15. The active station map is pre-populated, so the initial cloud deployment does not require an Admin upload.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Create `.streamlit/secrets.toml` using `.streamlit/secrets.toml.example`, set a unique password, then run:
```bash
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Push this folder's contents to a GitHub repository (private is recommended if the dataset should not be public).
2. In Streamlit Community Cloud, create an app from that repository and set the main file to `app.py`.
3. Add the following under App settings → Secrets:
```toml
[admin]
password = "YOUR_LONG_UNIQUE_PASSWORD"
```
4. Deploy. The processed station files are already included in the repository.

## Important storage note
The initial original and processed datasets are versioned in this repository and therefore available after app restarts. Files newly uploaded through the V15 Admin interface are written to the app's local filesystem; on hosted cloud services that filesystem may be ephemeral. To retain later uploads, add them to the repository and redeploy, or integrate durable object/database storage before treating the Admin upload library as permanent storage. Never commit real secrets.

## Notebook
`notebooks/FYP2_V15_aligned_experiment.ipynb` mirrors V15 preprocessing, feature engineering, chronological split, model definitions, common-timestamp evaluation, and diagnostic outputs. Run it from the repository root.
