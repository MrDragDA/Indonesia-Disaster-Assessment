"""Inference and reported-impact scoring for the V4 research prototype."""
from pathlib import Path
import math
import joblib
import pandas as pd

ARTIFACTS = Path(__file__).resolve().parent / 'model_artifacts'
LABELS = ['Low', 'Moderate', 'High']


def load_artifacts():
    # Load only the trusted, locally bundled model, never user-uploaded pickles.
    bundle = joblib.load(ARTIFACTS / 'selected_model.joblib')
    history = pd.read_csv(ARTIFACTS / 'historical_lookup.csv').set_index(['province', 'disaster_type'])
    locations = pd.read_csv(ARTIFACTS / 'locations.csv', dtype={'city_id': str}).drop_duplicates()
    return bundle, history, locations


def predict(bundle, history, province, city_id, disaster_type, month):
    """Use only the six features that the fitted pipeline expects."""
    key = (province, disaster_type)
    found = key in history.index
    count = int(history.loc[key, 'hist_records']) if found else 0
    mean = float(history.loc[key, 'hist_mean_score']) if found else 0.0
    row = pd.DataFrame([dict(province=province, city_id=str(city_id),
        disaster_type=disaster_type, month=str(month), hist_records=count,
        hist_mean_score=mean)])[bundle['features']]
    pipeline = bundle['pipeline']
    label = str(pipeline.predict(row)[0])
    scores = dict(zip(pipeline.classes_, pipeline.predict_proba(row)[0]))
    return label, scores, count, mean, found


def reported_severity(thresholds, deaths, missing, injured, damaged, flooded, facilities):
    """Replicate the V4 target definition; not a machine learning prediction."""
    casualties = deaths + missing + injured
    property_impact = damaged + flooded + facilities
    score = math.log1p(casualties) + math.log1p(property_impact)
    low, high = thresholds
    label = 'High' if deaths > 0 or missing > 0 or score >= high else 'Moderate' if score >= low else 'Low'
    return label, score, casualties, property_impact
