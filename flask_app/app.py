import os

# ----------------------------------
# TENSORFLOW ENVIRONMENT SETTINGS
# ----------------------------------

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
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

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve
)


# ----------------------------------
# FLASK APPLICATION
# ----------------------------------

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

        if not os.path.exists(RF_MODEL_PATH):
            raise FileNotFoundError(
                "Random Forest model not found."
            )

        rf_model = joblib.load(RF_MODEL_PATH)

    return rf_model


# ----------------------------------
# LOAD LSTM MODEL
# ----------------------------------

LSTM_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "lstm_time_based_model.keras"
)

if not os.path.exists(LSTM_MODEL_PATH):

    raise FileNotFoundError(
        f"LSTM model not found: {LSTM_MODEL_PATH}"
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

if not os.path.exists(SEQUENCE_PATH):

    raise FileNotFoundError(
        f"LSTM sequences not found: {SEQUENCE_PATH}"
    )

if not os.path.exists(METADATA_PATH):

    raise FileNotFoundError(
        f"LSTM metadata not found: {METADATA_PATH}"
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
        "Invalid LSTM sequence shape. Expected (7, 4)."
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

        location_sequence_indices[location_id] = int(
            latest_index
        )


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

        # HUMIDITY VALIDATION

        for column in ["Humidity9am", "Humidity3pm"]:

            value = input_data[column].iloc[0]

            if not 0 <= value <= 100:

                raise ValueError(
                    f"{column} must be between 0 and 100."
                )

        # CLOUD VALIDATION

        for column in ["Cloud9am", "Cloud3pm"]:

            value = input_data[column].iloc[0]

            if not 0 <= value <= 8:

                raise ValueError(
                    f"{column} must be between 0 and 8."
                )

        # MONTH VALIDATION

        month = input_data["Month"].iloc[0]

        if not month.is_integer() or not 1 <= month <= 12:

            raise ValueError(
                "Month must be between 1 and 12."
            )

        # NON-NEGATIVE VALIDATION

        non_negative_columns = [
            "Rainfall", "Evaporation", "Sunshine",
            "WindGustSpeed", "WindSpeed9am", "WindSpeed3pm"
        ]

        for column in non_negative_columns:

            if input_data[column].iloc[0] < 0:

                raise ValueError(
                    f"{column} cannot be negative."
                )

        # LOCATION VALIDATION

        location_value = input_data["Location"].iloc[0]

        if (
            not location_value.is_integer()
            or not 0 <= location_value < len(locations)
        ):

            raise ValueError(
                "Invalid Location selected."
            )

        # WIND DIRECTION VALIDATION

        for column in [
            "WindGustDir",
            "WindDir9am",
            "WindDir3pm"
        ]:

            value = input_data[column].iloc[0]

            if (
                not value.is_integer()
                or not 0 <= value < len(directions)
            ):

                raise ValueError(
                    f"Invalid {column} selected."
                )

        # RAIN TODAY VALIDATION

        rain_today = input_data["RainToday"].iloc[0]

        if rain_today not in [0, 1]:

            raise ValueError(
                "Rain Today must be No or Yes."
            )

        # RANDOM FOREST PREDICTION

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

    except Exception:

        app.logger.exception(
            "Random Forest prediction failed"
        )

        return render_template(
            "index.html",
            locations=locations,
            directions=directions,
            prediction_text="Prediction failed. Check server logs."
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

        # LOCATION

        location_name = data.get("location")

        if location_name not in locations:

            raise ValueError(
                "Invalid location."
            )

        location_id = locations.index(location_name)

        # REQUIRED INPUTS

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

        # CONVERT INPUTS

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

        # INPUT VALIDATION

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

        # SELECT HISTORICAL SEQUENCE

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

        # LSTM INFERENCE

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
            if rain_probability >= 55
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
            rain_probability >= 55
        )

        pump_on = (
            soil_is_dry
            and not rain_detected
            and not rain_predicted
        )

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

        # RESPONSE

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

    except Exception:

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

        # RANDOM FOREST AND LSTM COMPARISON

        comparison_path = os.path.join(
            RESULTS_DIR,
            "final_four_model_comparison.csv"
        )

        comparison_df = pd.read_csv(
            comparison_path
        )

        comparison = comparison_df.to_dict(
            orient="records"
        )

# RANDOM FOREST CONFUSION MATRIX

        rf_cm_path = os.path.join(
            RESULTS_DIR,
            "time_based_rf_confusion_matrix.csv"
        )

        rf_cm_df = pd.read_csv(
            rf_cm_path,
            index_col=0
        )

        rf_cm = rf_cm_df.values.astype(int).tolist()

        # FAIR LSTM CONFUSION MATRIX

        lstm_cm_path = os.path.join(
            RESULTS_DIR,
            "time_based_lstm_confusion_matrix.csv"
        )

        lstm_cm_df = pd.read_csv(
            lstm_cm_path,
            index_col=0
        )

        lstm_cm = lstm_cm_df.values.astype(int).tolist()

        # ACTUAL LSTM EVALUATION METRICS

        lstm_metrics_path = os.path.join(
            RESULTS_DIR,
            "lstm_time_based_final_evaluation.csv"
        )

        lstm_evaluation_df = pd.read_csv(
            lstm_metrics_path
        )

        if lstm_evaluation_df.empty:

            raise ValueError(
                "LSTM evaluation file contains no results."
            )

        lstm_metrics = lstm_evaluation_df.iloc[0].to_dict()
        lstm_metrics["F1 Score"] = lstm_metrics.pop("F1_Score", lstm_metrics.get("F1 Score"))
        lstm_metrics["ROC AUC"] = lstm_metrics.pop("ROC_AUC", lstm_metrics.get("ROC AUC"))

        evaluation_time = os.path.getmtime(
            lstm_metrics_path
        )

        return render_template(
            "results.html",
            comparison=comparison,
            rf_cm=rf_cm,
            lstm_cm=lstm_cm,
            lstm_metrics=lstm_metrics,
            evaluation_time=evaluation_time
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

    image_path = os.path.join(
        RESULTS_DIR,
        filename
    )

    if not os.path.isfile(image_path):

        return (
            "Image not found. Run model evaluation first.",
            404
        )

    response = send_from_directory(
        RESULTS_DIR,
        filename
    )

    response.headers["Cache-Control"] = (
        "no-cache, no-store, must-revalidate"
    )

    response.headers["Pragma"] = "no-cache"

    response.headers["Expires"] = "0"

    return response


# ----------------------------------
# API - LATEST LSTM METRICS
# ----------------------------------

@app.route("/api/model-results")
def model_results():

    try:

        metrics_path = os.path.join(
            RESULTS_DIR,
            "lstm_time_based_final_evaluation.csv"
        )

        if not os.path.exists(metrics_path):

            return jsonify({
                "success": False,
                "error": "LSTM evaluation results not found."
            }), 404

        metrics_df = pd.read_csv(
            metrics_path
        )

        if metrics_df.empty:

            return jsonify({
                "success": False,
                "error": "No evaluation metrics available."
            }), 404

        metrics = metrics_df.iloc[0].to_dict()

        return jsonify({

            "success": True,

            "metrics": metrics,

            "last_updated": os.path.getmtime(
                metrics_path
            )

        })

    except Exception:

        app.logger.exception(
            "Unable to load model results API"
        )

        return jsonify({
            "success": False,
            "error": "Unable to load model results."
        }), 500


# ----------------------------------
# API - INTERACTIVE MODEL CHART DATA
# ----------------------------------

# ----------------------------------
# API - INTERACTIVE MODEL CHART DATA
# ----------------------------------

@app.route("/api/chart-data")
def chart_data():

    try:

        # FILE PATHS

        history_path = os.path.join(
            RESULTS_DIR,
            "lstm_time_based_training_history.npz"
        )

        metrics_path = os.path.join(
            RESULTS_DIR,
            "lstm_time_based_final_evaluation.csv"
        )

        confusion_path = os.path.join(
            RESULTS_DIR,
            "time_based_lstm_confusion_matrix.csv"
        )

        curve_path = os.path.join(
            RESULTS_DIR,
            "lstm_time_based_curve_data.npz"
        )

        required_files = [
            history_path,
            metrics_path,
            confusion_path,
            curve_path
        ]

        for file_path in required_files:

            if not os.path.exists(file_path):

                raise FileNotFoundError(
                    f"Required file not found: {file_path}"
                )

        # 1. TRAINING HISTORY

        history_data = np.load(
            history_path
        )

        loss = history_data["loss"].tolist()

        val_loss = history_data["val_loss"].tolist()

        accuracy = history_data["accuracy"].tolist()

        val_accuracy = history_data["val_accuracy"].tolist()

        epochs = list(
            range(1, len(loss) + 1)
        )

        # 2. ACTUAL EVALUATION METRICS

        metrics_df = pd.read_csv(
            metrics_path
        )

        if metrics_df.empty:

            raise ValueError(
                "Evaluation metrics are empty."
            )

        metrics = metrics_df.iloc[0].to_dict()

        metrics["F1 Score"] = metrics.pop(
            "F1_Score",
            metrics.get("F1 Score")
        )

        metrics["ROC AUC"] = metrics.pop(
            "ROC_AUC",
            metrics.get("ROC AUC")
        )

        required_metric_names = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC AUC"
        ]

        for metric_name in required_metric_names:

            if metric_name not in metrics:

                raise ValueError(
                    f"Missing metric: {metric_name}"
                )

            metrics[metric_name] = float(
                metrics[metric_name]
            )

        # 3. ACTUAL CONFUSION MATRIX

        confusion_df = pd.read_csv(
            confusion_path,
            index_col=0
        )

        confusion_matrix = (
            confusion_df.values.astype(int).tolist()
        )

        if (
            len(confusion_matrix) != 2
            or len(confusion_matrix[0]) != 2
            or len(confusion_matrix[1]) != 2
        ):

            raise ValueError(
                "Invalid LSTM confusion matrix shape."
            )

        # 4. LOAD PRECOMPUTED ROC AND PR CURVE DATA

        curve_data = np.load(
            curve_path
        )

        fpr = curve_data["fpr"]

        tpr = curve_data["tpr"]

        precision = curve_data["precision"]

        recall = curve_data["recall"]

        # RESPONSE

        return jsonify({

            "success": True,

            "epochs": epochs,

            "loss": loss,

            "val_loss": val_loss,

            "accuracy": accuracy,

            "val_accuracy": val_accuracy,

            "metrics": metrics,

            "confusion_matrix": confusion_matrix,

            "roc": {

                "fpr": fpr.tolist(),

                "tpr": tpr.tolist()

            },

            "precision_recall": {

                "precision": precision.tolist(),

                "recall": recall.tolist()

            },

            "last_updated": os.path.getmtime(
                metrics_path
            )

        })

    except Exception as error:

        app.logger.exception(
            "Interactive chart data loading failed"
        )

        return jsonify({

            "success": False,

            "error": str(error)

        }), 500


# ----------------------------------
# RUN APPLICATION
# ----------------------------------

if __name__ == "__main__":

    port = int(
        os.environ.get("PORT", 5000)
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
        use_reloader=False
    )

@app.route("/api/model-comparison")
def model_comparison():

    import pandas as pd
    from pathlib import Path

    comparison = pd.read_csv(
        Path(__file__).resolve().parent.parent / "results" / "final_four_model_comparison_22feature.csv"
    )

    return jsonify(
        comparison.to_dict(orient="records")
    )


@app.route("/api/lstm-improvement")
def lstm_improvement():

    import pandas as pd
    from pathlib import Path

    improvement = pd.read_csv(
        Path(__file__).resolve().parent.parent / "results" / "lstm_improvement_analysis.csv"
    )

    return jsonify(
        improvement.to_dict(orient="records")
    )
