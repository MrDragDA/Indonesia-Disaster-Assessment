# Indonesia Disaster Severity Assessment

Single-page Streamlit academic prototype for the data mining project. Includes the supplied fitted Random Forest (Experiment D), historical lookup and locations. No training or API keys needed.

## Local setup (Python 3.12 recommended)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Assessment modes

- Predict: trained Random Forest using six original features and frozen historical training summaries.
- Calculate: V4 formula and exported thresholds using six known reported counts.
- Compare: display both outputs separately. Actual impacts never enter the classifier.

The historical cutoff is May 19, 2024. The app is an educational prototype, not an emergency warning or operational decision system. Scores are uncalibrated. Do not load untrusted joblib files. Scikit-learn is pinned to the exported training version (1.7.2); other dependency pins are compatible targets, not verified training versions.

## Research Notebook

The complete data mining methodology, preprocessing,
exploratory data analysis, model training, and
experimental evaluation are available in the V4
research notebook.

[View V4 Research Notebook](notebooks/Disaster_Data_Mining_V4.ipynb)
