import os

# ----------------------------------
# TENSORFLOW ENVIRONMENT SETTINGS
# ----------------------------------

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from flask import (
    Flask,
    render_template,
    request,
    send_from_directory,
    jsonify
)

from tensorflow.keras.models import load_model


app = Flask(__name__)


# ----------------------------------
# TENSORFLOW CONFIGURATION
# ----------------------------------

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# ----------------------------------
# PROJECT PATHS
# ----------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RESULTS_DIR = os.path.join(BASE_DIR, "results")


# ----------------------------------
# RANDOM FOREST MODEL - LAZY LOADING
# ----------------------------------

RF_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_random_forest.pkl"
)

rf_model = None


def get_rf_model():

    global rf_model

    if rf_model is None:
        rf_model = joblib.load(RF_MODEL_PATH)

    return rf_model


# ----------------------------------
# LOAD LSTM MODEL
# ----------------------------------

LSTM_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "lstm_rainfall_model.keras"
)

lstm_model = load_model(
    LSTM_MODEL_PATH,
    compile=False
)


# ----------------------------------
# LOAD LSTM SEQUENCES
# ----------------------------------

SEQUENCE_PATH = os.path.join(
    DATASET_DIR,
    "lstm_sequences.npz"
)

METADATA_PATH = os.path.join(
    DATASET_DIR,
    "lstm_sequence_metadata.csv"
)

sequence_data = np.load(SEQUENCE_PATH)

X_sequences = sequence_data["X"]

sequence_metadata = pd.read_csv(
    METADATA_PATH
)

if len(X_sequences) != len(sequence_metadata):
    raise ValueError(
        "LSTM sequences and metadata counts do not match."
    )

if X_sequences.shape[1:] != (7, 4):
    raise ValueError(
        "Invalid LSTM sequence shape."
    )


# ----------------------------------
# LOCATION MAPPING
# ----------------------------------

locations = [
    "AliceSprings", "Brisbane", "Cairns", "Canberra",
    "Cobar", "CoffsHarbour", "Darwin", "Hobart",
    "Melbourne", "MelbourneAirport", "Mildura", "Moree",
    "MountGambier", "NorfolkIsland", "Nuriootpa", "Perth",
    "PerthAirport", "Portland", "Sale", "Sydney",
    "SydneyAirport", "Townsville", "WaggaWagga",
    "Watsonia", "Williamtown", "Woomera"
]


directions = [
    "E", "ENE", "ESE", "N", "NE", "NNE", "NNW", "NW",
    "S", "SE", "SSE", "SSW", "SW", "W", "WNW", "WSW"
]


# ----------------------------------
# PRECOMPUTE LATEST SEQUENCE PER LOCATION
# ----------------------------------

location_sequence_indices = {}

for location_id in range(len(locations)):

    mask = (
        sequence_metadata["Location"] == location_id
    ).to_numpy()

    matching_indices = np.where(mask)[0]

    if len(matching_indices) > 0:

        dates = pd.to_datetime(
            sequence_metadata.iloc[
                matching_indices
            ]["End_Date"]
        )

        latest_index = matching_indices[
            dates.argmax()
        ]

        location_sequence_indices[
            location_id
        ] = int(latest_index)


# ----------------------------------
# HOME ROUTE
# ----------------------------------

@app.route("/")
def home():

    return render_template(
        "index.html",
        locations=locations,
        directions=directions
    )


# ----------------------------------
# RANDOM FOREST PREDICTION
# ----------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    features = [
        "Location", "MinTemp", "MaxTemp", "Rainfall",
        "Evaporation", "Sunshine", "WindGustDir",
        "WindGustSpeed", "WindDir9am", "WindDir3pm",
        "WindSpeed9am", "WindSpeed3pm",
        "Humidity9am", "Humidity3pm",
        "Pressure9am", "Pressure3pm",
        "Cloud9am", "Cloud3pm", "Temp9am", "Temp3pm",
        "RainToday", "Month"
    ]

    try:

        values = [
            float(request.form[feature])
            for feature in features
        ]

        input_data = pd.DataFrame(
            [values],
            columns=features
        )

        for column in ["Humidity9am", "Humidity3pm"]:

            value = input_data[column].iloc[0]

            if not 0 <= value <= 100:
                raise ValueError(
                    f"{column} must be between 0 and 100."
                )

        for column in ["Cloud9am", "Cloud3pm"]:

            value = input_data[column].iloc[0]

            if not 0 <= value <= 8:
                raise ValueError(
                    f"{column} must be between 0 and 8."
                )

        month = input_data["Month"].iloc[0]

        if not month.is_integer() or not 1 <= month <= 12:
            raise ValueError(
                "Month must be between 1 and 12."
            )

        non_negative_columns = [
            "Rainfall", "Evaporation", "Sunshine",
            "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm"
        ]

        for column in non_negative_columns:

            if input_data[column].iloc[0] < 0:
                raise ValueError(
                    f"{column} cannot be negative."
                )

        if not 0 <= input_data["Location"].iloc[0] < len(locations):
            raise ValueError("Invalid Location selected.")

        for column in [
            "WindGustDir",
            "WindDir9am",
            "WindDir3pm"
        ]:

            value = input_data[column].iloc[0]

            if not value.is_integer() or not 0 <= value < len(directions):
                raise ValueError(
                    f"Invalid {column} selected."
                )

        rain_today = input_data["RainToday"].iloc[0]

        if rain_today not in [0, 1]:
            raise ValueError(
                "Rain Today must be No or Yes."
            )

        prediction = get_rf_model().predict(
            input_data
        )[0]

        result = (
            "Rain Tomorrow"
            if prediction == 1
            else "No Rain Tomorrow"
        )

        return render_template(
            "index.html",
            locations=locations,
            directions=directions,
            prediction_text=result
        )

    except ValueError as error:

        return render_template(
            "index.html",
            locations=locations,
            directions=directions,
            prediction_text=f"Invalid Input: {error}"
        )

    except Exception as error:

        app.logger.exception(
            "Random Forest prediction failed"
        )

        return render_template(
            "index.html",
            locations=locations,
            directions=directions,
            prediction_text=f"Prediction Error: {error}"
        )


# ----------------------------------
# ACTUAL LSTM SIMULATOR API
# ----------------------------------

@app.route("/api/lstm-predict", methods=["POST"])
def lstm_predict():

    try:

        data = request.get_json(silent=True)

        if not isinstance(data, dict):

            return jsonify({
                "success": False,
                "error": "Invalid or missing JSON request data."
            }), 400

        location_name = data.get("location")

        if location_name not in locations:
            raise ValueError("Invalid location.")

        location_id = locations.index(location_name)

        required_fields = [
            "temperature",
            "humidity",
            "pressure",
            "wind_speed",
            "soil_moisture",
            "dry_threshold"
        ]

        for field in required_fields:

            if field not in data or data[field] is None:
                raise ValueError(
                    f"Missing input: {field}"
                )

        temperature = float(data["temperature"])
        humidity = float(data["humidity"])
        pressure = float(data["pressure"])
        wind_speed = float(data["wind_speed"])

        soil_moisture = float(data["soil_moisture"])
        dry_threshold = float(data["dry_threshold"])

        rain_sensor = str(
            data.get("rain_sensor", "DRY")
        ).upper()

        numeric_values = [
            temperature,
            humidity,
            pressure,
            wind_speed,
            soil_moisture,
            dry_threshold
        ]

        if not all(
            np.isfinite(value)
            for value in numeric_values
        ):
            raise ValueError(
                "Input values must be valid numbers."
            )

        if not 0 <= humidity <= 100:
            raise ValueError(
                "Humidity must be between 0 and 100."
            )

        if not 850 <= pressure <= 1100:
            raise ValueError(
                "Pressure must be between 850 and 1100 hPa."
            )

        if wind_speed < 0:
            raise ValueError(
                "Wind speed cannot be negative."
            )

        if not -10 <= temperature <= 60:
            raise ValueError(
                "Invalid temperature."
            )

        if not 0 <= soil_moisture <= 100:
            raise ValueError(
                "Soil moisture must be between 0 and 100."
            )

        if not 0 <= dry_threshold <= 100:
            raise ValueError(
                "Dry threshold must be between 0 and 100."
            )

        if rain_sensor not in ["DRY", "WET"]:
            raise ValueError(
                "Rain sensor must be DRY or WET."
            )

        # SELECT PRECOMPUTED HISTORICAL SEQUENCE

        sequence_index = location_sequence_indices.get(
            location_id
        )

        if sequence_index is None:

            return jsonify({
                "success": False,
                "error": "No historical sequence found for this location."
            }), 404

        input_sequence = X_sequences[
            sequence_index
        ].copy()

        # UPDATE LATEST WEATHER TIMESTEP

        input_sequence[-1] = [
            temperature,
            humidity,
            pressure,
            wind_speed
        ]

        model_input = np.expand_dims(
            input_sequence,
            axis=0
        ).astype(np.float32)

        # DIRECT LSTM INFERENCE

        prediction_output = lstm_model(
            model_input,
            training=False
        )

        probability = float(
            prediction_output.numpy()[0][0]
        )

        rain_probability = round(
            probability * 100,
            2
        )

        rain_prediction = (
            "Rain Expected"
            if rain_probability >= 50
            else "No Rain Expected"
        )

        # PUMP DECISION

        soil_is_dry = (
            soil_moisture < dry_threshold
        )

        rain_detected = (
            rain_sensor == "WET"
        )

        rain_predicted = (
            rain_probability >= 50
        )

        if (
            soil_is_dry
            and not rain_detected
            and not rain_predicted
        ):

            pump_on = True

        else:

            pump_on = False

        pump_status = (
            "PUMP ON"
            if pump_on
            else "PUMP OFF"
        )

        relay_status = (
            "HIGH"
            if pump_on
            else "LOW"
        )

        return jsonify({

            "success": True,

            "location": location_name,

            "rain_probability": rain_probability,

            "rain_prediction": rain_prediction,

            "soil_moisture": soil_moisture,

            "soil_is_dry": soil_is_dry,

            "rain_detected": rain_detected,

            "rain_predicted": rain_predicted,

            "pump_status": pump_status,

            "relay_status": relay_status,

            "sequence_start": str(
                sequence_metadata.iloc[
                    sequence_index
                ]["Start_Date"]
            ),

            "sequence_end": str(
                sequence_metadata.iloc[
                    sequence_index
                ]["End_Date"]
            ),

            "sequence_type": (
                "6 historical weather days + "
                "1 user-input weather timestep"
            )

        })

    except (ValueError, TypeError) as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception as error:

        app.logger.exception(
            "LSTM prediction failed"
        )

        return jsonify({
            "success": False,
            "error": "Prediction failed. Check the Flask server logs."
        }), 500


# ----------------------------------
# RESULTS DASHBOARD
# ----------------------------------

@app.route("/results")
def results():

    try:

        # RANDOM FOREST AND LSTM FAIR COMPARISON

        comparison_df = pd.read_csv(
            os.path.join(
                RESULTS_DIR,
                "fair_rf_lstm_comparison.csv"
            )
        )

        comparison = comparison_df.to_dict(
            orient="records"
        )

        # ANN EVALUATION

        ann_df = pd.read_csv(
            os.path.join(
                RESULTS_DIR,
                "ann_evaluation.csv"
            )
        )

        ann_comparison = ann_df.to_dict(
            orient="records"
        )

        comparison.extend(ann_comparison)

        # RANDOM FOREST CONFUSION MATRIX

        rf_cm_df = pd.read_csv(
            os.path.join(
                RESULTS_DIR,
                "fair_rf_confusion_matrix.csv"
            ),
            index_col=0
        )

        rf_cm = rf_cm_df.values.astype(int).tolist()

        # LSTM CONFUSION MATRIX

        lstm_cm_df = pd.read_csv(
            os.path.join(
                RESULTS_DIR,
                "fair_lstm_confusion_matrix.csv"
            ),
            index_col=0
        )

        lstm_cm = lstm_cm_df.values.astype(int).tolist()

        # ACTUAL LSTM EVALUATION METRICS

        lstm_evaluation_df = pd.read_csv(
            os.path.join(
                RESULTS_DIR,
                "lstm_evaluation.csv"
            )
        )

        lstm_metrics = (
            lstm_evaluation_df.iloc[0].to_dict()
        )

        return render_template(
            "results.html",
            comparison=comparison,
            rf_cm=rf_cm,
            lstm_cm=lstm_cm,
            lstm_metrics=lstm_metrics
        )

    except Exception as error:

        app.logger.exception(
            "Results dashboard loading failed"
        )

        return (
            f"Unable to load evaluation results: {error}",
            500
        )


# ----------------------------------
# RESULTS IMAGE ROUTE
# ----------------------------------

@app.route("/results-images/<filename>")
def result_images(filename):

    allowed_files = [

        "all_features_ANN_confusion_matrix.png",

        "selected_features_ANN_confusion_matrix.png",

        "lstm_confusion_matrix.png",

        "lstm_loss_curve.png",

        "lstm_roc_curve.png",

        "lstm_precision_recall_curve.png"

    ]

    if filename not in allowed_files:

        return "File not found", 404

    return send_from_directory(
        RESULTS_DIR,
        filename
    )


# ----------------------------------
# RUN APPLICATION
# ----------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )