import pickle
import json
import numpy as np
import os
from flask import Flask, request, render_template
import logging

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# ================== Model Utilities ==================

__locations = None
__data_columns = None
__model = None

def get_estimated_price(location, total_sqft, bhk, bath):
    logger.debug(f"Estimating price for location={location}, total_sqft={total_sqft}, bhk={bhk}, bath={bath}")
    try:
        loc_index = __data_columns.index(location.lower())
    except ValueError:
        loc_index = -1

    x = np.zeros(len(__data_columns))
    x[0] = total_sqft
    x[1] = bath
    x[2] = bhk
    if loc_index >= 0:
        x[loc_index] = 1

    return round(__model.predict([x])[0], 2)

def get_location_names():
    return __locations

def load_saved_artifacts():
    logger.info("Loading saved artifacts...start")
    global __data_columns, __locations, __model

    artifacts_dir = os.path.join(os.path.dirname(__file__), 'artifacts')
    columns_file = os.path.join(artifacts_dir, "columns.json")
    model_file = os.path.join(artifacts_dir, "banglore_home_prices_model.pickle")

    if not os.path.exists(columns_file):
        logger.error(f"Columns file not found: {columns_file}")
        raise FileNotFoundError(f"Columns file not found: {columns_file}")
    if not os.path.exists(model_file):
        logger.error(f"Model file not found: {model_file}")
        raise FileNotFoundError(f"Model file not found: {model_file}")

    with open(columns_file, "r") as f:
        __data_columns = json.load(f)['data_columns']
        __locations = __data_columns[3:]  # First 3 columns are sqft, bath, bhk

    with open(model_file, "rb") as f:
        __model = pickle.load(f)

    logger.info("Loading saved artifacts...done")

# ================== Flask App ==================

app = Flask(__name__, template_folder='templates', static_folder='static')

@app.route('/')
def home():
    logger.debug("Serving home page")
    return render_template('app.html', result=None, locations=get_location_names())

@app.route('/predict_home_price', methods=['POST'])
def predict_home_price():
    logger.debug(f"Received request for /predict_home_price with data: {request.form}")
    try:
        total_sqft = float(request.form['total_sqft'])
        location = request.form['location']
        bhk = int(request.form['bhk'])
        bath = int(request.form['bath'])

        # Input validation
        if total_sqft < 500 or total_sqft > 10000:
            return render_template('app.html', result="❌ Square footage must be between 500 and 10,000", locations=get_location_names())
        if bhk < 1 or bhk > 5:
            return render_template('app.html', result="❌ BHK must be between 1 and 5", locations=get_location_names())
        if bath < 1 or bath > 5:
            return render_template('app.html', result="❌ Bathrooms must be between 1 and 5", locations=get_location_names())
        if location.lower() not in [loc.lower() for loc in __locations]:
            return render_template('app.html', result=f"❌ Invalid location. Choose from: {', '.join(__locations)}", locations=get_location_names())

        estimated_price = get_estimated_price(location, total_sqft, bhk, bath)
        return render_template('app.html', result=f"✅ Estimated Price: {estimated_price} Lakhs", locations=get_location_names())

    except Exception as e:
        logger.error(f"Invalid input: {str(e)}")
        return render_template('app.html', result="❌ Invalid input. Please check all fields.", locations=get_location_names())

# ================== Run Server ==================

if __name__ == "__main__":
    logger.info("Starting Python Flask Server For Home Price Prediction...")
    try:
        load_saved_artifacts()
    except Exception as e:
        logger.error(f"Failed to load artifacts: {str(e)}")
        raise
    if __model is None:
        logger.error("Model failed to load. Check artifact files.")
        raise RuntimeError("Model failed to load")
    app.run(host='0.0.0.0', port=int(os.environ.get("PORT", 5000)), debug=True)
