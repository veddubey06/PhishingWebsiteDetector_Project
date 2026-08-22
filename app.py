from flask import Flask, render_template, request
from urllib.parse import urlparse
import joblib
import pandas as pd

from feature_extractor import extract_features

app = Flask(__name__)

# Model performance metrics
accuracy = 90.68
precision = 89.70
recall = 94.07
f1_score = 91.83

# Load the trained model
model = joblib.load("models/best_model.pkl")

# Exact feature names used during training
feature_names = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "port",
    "HTTPS_token"
]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    url = request.form["url"]

    # Basic URL validation
    parsed_url = urlparse(url)

    if not parsed_url.scheme or not parsed_url.netloc:
        return render_template(
            "index.html",
            error="Please enter a valid URL, such as https://example.com",
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score
        )

    # Extract 10 features
    features = extract_features(url)

    # Create a DataFrame
    features_df = pd.DataFrame(
        [features], 
        columns=feature_names
    )

    # Make prediction
    prediction = model.predict(features_df)[0]

    # Get Prediction Probability
    probabilities = model.predict_proba(features_df)[0]

    phishing_probability = probabilities[0]
    legitimate_probability = probabilities[1]

    # Determine Result
    if prediction == -1:
        result = "PHISHING WEBSITE"
        result_class = "phishing"
    else:
        result = "LEGITIMATE WEBSITE"
        result_class = "legitimate"

    return render_template(
        "index.html",
        result=result,
        result_class=result_class,
        url=url,
        phishing_probability=phishing_probability,
        legitimate_probability=legitimate_probability,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1_score
    )

if __name__ == "__main__":
    app.run(debug=True)