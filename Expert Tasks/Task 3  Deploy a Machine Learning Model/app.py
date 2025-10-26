# app.py
from flask import Flask, request, jsonify
import joblib
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load trained model
model = joblib.load("C:/Users/PMLS/Downloads/youngdev/Expert Tasks/Task 3  Deploy a Machine Learning Model/iris_model.pkl")


@app.route("/")
def home():
    return {"message": "Iris Model API is running!"}

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Expect JSON input: {"features": [5.1, 3.5, 1.4, 0.2]}
        data = request.get_json()
        features = np.array(data["features"]).reshape(1, -1)

        # Make prediction
        prediction = model.predict(features)[0]
        return jsonify({
            "prediction": int(prediction),
            "class_name": ["setosa", "versicolor", "virginica"][prediction]
        })
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
