# =============================================
# Logistic Regression model training + persistence
# =============================================
# Output folder structure (on successful run):
# saved_models/logistic_regression/
#   - disease_model.pkl
#   - label_encoder.pkl
#   - symptom_columns.pkl
#
# Usage (local or website):
# from save_logistic_model import load_model_artifacts, predict_top_k
# model, le, symptom_columns = load_model_artifacts()
# results = predict_top_k(['fever', 'cough'], model, le, symptom_columns, k=3)
#
# For API:
# POST /predict {"symptoms": ["fever", "cough"]}
# =============================================
import os
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from imblearn.combine import SMOTEENN


SAVE_DIR = r'saved_models/logistic_regression'
MODEL_FILE = os.path.join(SAVE_DIR, 'disease_model.pkl')
LABEL_ENCODER_FILE = os.path.join(SAVE_DIR, 'label_encoder.pkl')
SYMPTOM_COLUMNS_FILE = os.path.join(SAVE_DIR, 'symptom_columns.pkl')


def train_and_save_logistic_model(
    data_path=r'data\feature_selection\final_dataset.csv',
    save_dir=SAVE_DIR,
    model_file=MODEL_FILE,
    label_encoder_file=LABEL_ENCODER_FILE,
    symptom_columns_file=SYMPTOM_COLUMNS_FILE,
    min_samples_class=50,
    random_state=42
):
    df = pd.read_csv(data_path)
    df['prognosis'] = df['prognosis'].str.replace(' ', '_')

    class_counts = df['prognosis'].value_counts()
    valid_classes = class_counts[class_counts >= min_samples_class].index
    df = df[df['prognosis'].isin(valid_classes)]

    feature_cols = [c for c in df.columns if c != 'prognosis']
    zero_cols = df[feature_cols].columns[df[feature_cols].sum(axis=0) == 0].tolist()
    df.drop(columns=zero_cols, inplace=True)

    X = df.drop(columns=['prognosis'])
    symptom_columns = X.columns.tolist()

    le = LabelEncoder()
    y = le.fit_transform(df['prognosis'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    smoteenn = SMOTEENN(random_state=random_state)
    X_train_bal, y_train_bal = smoteenn.fit_resample(X_train, y_train)

    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(X_train_bal, y_train_bal)

    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(model, model_file)
    joblib.dump(le, label_encoder_file)
    joblib.dump(symptom_columns, symptom_columns_file)

    print('Saved model artifacts:')
    print(' -', os.path.abspath(model_file))
    print(' -', os.path.abspath(label_encoder_file))
    print(' -', os.path.abspath(symptom_columns_file))

    return model, le, symptom_columns


def load_model_artifacts(
    model_file=MODEL_FILE,
    label_encoder_file=LABEL_ENCODER_FILE,
    symptom_columns_file=SYMPTOM_COLUMNS_FILE
):
    model = joblib.load(model_file)
    label_encoder = joblib.load(label_encoder_file)
    symptom_columns = joblib.load(symptom_columns_file)
    return model, label_encoder, symptom_columns


# helper functions for website-side prediction

def build_input_vector(selected_symptoms, symptom_columns):
    selected_set = set(sym.strip().lower() for sym in selected_symptoms)
    x = np.array([
        1 if symptom.lower() in selected_set else 0
        for symptom in symptom_columns
    ]).reshape(1, -1)
    return x


def get_probabilities(model, X):
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)

    if hasattr(model, 'decision_function'):
        scores = model.decision_function(X)
        if scores.ndim == 1:
            probs_pos = 1 / (1 + np.exp(-scores))
            probs = np.vstack([1 - probs_pos, probs_pos]).T
            return probs

        exp_scores = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    raise ValueError('Model must support predict_proba or decision_function.')


def predict_top_k(selected_symptoms, model, label_encoder, symptom_columns, k=3):
    X = build_input_vector(selected_symptoms, symptom_columns)
    probs = get_probabilities(model, X)[0]

    top_k_idx = np.argsort(probs)[::-1][:k]
    results = []
    for idx in top_k_idx:
        disease = label_encoder.inverse_transform([idx])[0]
        confidence = float(probs[idx])
        results.append({"disease": disease, "confidence": confidence})

    return results


# =============================================
# Flask API for website integration
# =============================================

def create_app():
    app = Flask(__name__)

    # load model once on startup
    model, label_encoder, symptom_columns = load_model_artifacts()

    @app.route('/health', methods=['GET'])
    def health():
        return jsonify({'status': 'ok'})

    @app.route('/predict', methods=['POST'])
    def predict():
        req = request.get_json(force=True)
        selected_symptoms = req.get('symptoms', [])
        if not isinstance(selected_symptoms, list) or not selected_symptoms:
            return jsonify({'error': 'Please provide symptoms as a non-empty list.'}), 400

        k = int(req.get('k', 3))
        k = max(1, min(10, k))

        results = predict_top_k(selected_symptoms, model, label_encoder, symptom_columns, k=k)
        return jsonify({'predictions': results})

    return app


if __name__ == '__main__':
    # offline training + save
    model, label_encoder, symptom_columns = train_and_save_logistic_model()
    sample_symptoms = symptom_columns[:5]
    print('Sample predict:', predict_top_k(sample_symptoms, model, label_encoder, symptom_columns, k=3))

    # start API server for website usage
    app = create_app()
    app.run(host='0.0.0.0', port=5000, debug=True)