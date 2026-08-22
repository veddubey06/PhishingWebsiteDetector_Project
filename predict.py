import joblib
import pandas as pd

from feature_extractor import extract_features


# Load trained model
model = joblib.load("models/best_model.pkl")


# EXACT feature names used during model training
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


# Get URL from user
url = input("Enter URL: ")


# Extract 10 features
features = extract_features(url)


# Create DataFrame using exact training feature names
features_df = pd.DataFrame(
    [features],
    columns=feature_names
)


# Make prediction
prediction = model.predict(features_df)[0]

probabilities = model.predict_proba(features_df)[0]


# Display feature vector
print("\nFeature Vector:")
print(features)


# Display prediction
print("\nPrediction Value:")
print(prediction)


# Display final result
print("\nPrediction Probabilities:")
print("Phishing (-1):", probabilities[0])
print("Legitimate (1):", probabilities[1])

if prediction == -1:
    print("\nResult: PHISHING WEBSITE")
else:
    print("\nResult: LEGITIMATE WEBSITE")
