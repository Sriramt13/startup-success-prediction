from flask import Flask, render_template, request
import joblib
import os
import numpy as np

app = Flask(__name__)

# Load trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'random_forest_model.pkl')
model = joblib.load(MODEL_PATH)

# 🔑 EXACT feature order used during training (28 features)
FEATURE_NAMES = [
    'latitude', 'longitude',
    'age_first_funding_year',
    'age_first_milestone_year',
    'relationships',
    'funding_rounds',
    'funding_total_usd',
    'milestones',
    'is_CA', 'is_NY', 'is_MA', 'is_TX', 'is_otherstate',
    'is_software', 'is_web', 'is_mobile', 'is_enterprise',
    'is_advertising', 'is_gamesvideo', 'is_ecommerce',
    'is_biotech', 'is_consulting', 'is_othercategory',
    'has_VC', 'has_angel', 'has_roundA',
    'avg_participants',
    'is_top500'
]

# ---------------- HOME / INDEX ----------------
@app.route('/')
def index():
    return render_template('index.html')

# ---------------- PREDICTION ----------------
@app.route('/predict', methods=['POST'])
def predict():

    # Read user inputs from form
    user_input = {
        'funding_total_usd': float(request.form['funding_total_usd']),
        'funding_rounds': float(request.form['funding_rounds']),
        'relationships': float(request.form['relationships']),
        'milestones': float(request.form['milestones']),
        'has_VC': float(request.form['has_VC']),
        'is_top500': float(request.form['is_top500'])
    }

    # Build full 28-feature input (missing features = 0)
    input_vector = []
    for feature in FEATURE_NAMES:
        input_vector.append(user_input.get(feature, 0))

    input_data = np.array([input_vector])

    # Prediction with confidence
    proba = model.predict_proba(input_data)[0]
    prediction = int(np.argmax(proba))
    confidence = round(proba[prediction] * 100, 2)

    if prediction == 1:
        result = f"Startup is likely to be SUCCESSFUL ({confidence}% confidence)"
    else:
        result = f"Startup is likely to FAIL ({confidence}% confidence)"

    return render_template('result.html', prediction=result)

# ---------------- EXTRA PAGES ----------------
@app.route('/home')
def home_page():
    return render_template('home.html')

@app.route('/adaptivity')
def adaptivity_page():
    return render_template('adaptivity.html')

# ---------------- RUN APP ----------------
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000)

