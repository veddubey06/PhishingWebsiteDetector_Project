import joblib

model = joblib.load("models/best_model.pkl")

print("Model feature names:")
print(model.feature_names_in_)

print("\nNumber of features:")
print(len(model.feature_names_in_))