from scipy.io import arff
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import joblib


def convert_bytes(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value

data, meta = arff.loadarff("data/Training Dataset.arff")
#Reads your .arff file. data → actual dataset meta → information about the attributes/features.

df = pd.DataFrame(data)
#converts the dataset into a Pandas DataFrame.

df = df.map(convert_bytes)

df = df.astype(int) #astype(int) tells Pandas: "Convert the values in the DataFrame into integers."

x = df.drop("Result", axis=1)
y = df["Result"]

selected_features = [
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

x_10 = df[selected_features]

x_train, x_test, y_train, y_test = train_test_split(
    x_10,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

decision_tree = DecisionTreeClassifier(random_state=42)
decision_tree.fit(x_train, y_train)
dt_pred = decision_tree.predict(x_test)

svm_model = SVC()
svm_model.fit(x_train, y_train)
svm_pred = svm_model.predict(x_test)

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
)
random_forest.fit(x_train, y_train)
joblib.dump(random_forest, "models/best_model.pkl")
rf_pred = random_forest.predict(x_test)


cm = confusion_matrix(y_test, rf_pred)

phishing_precision = precision_score(
y_test, 
rf_pred, 
pos_label=-1
)

phishing_recall = recall_score(
y_test, 
rf_pred, 
pos_label=-1
)

phishing_f1 = f1_score(
y_test, 
rf_pred, 
pos_label=-1
)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label=1)
recall = recall_score(y_test, y_pred, pos_label=1)
f1 = f1_score(y_test, y_pred, pos_label=1)

dt_accuracy = accuracy_score(y_test, dt_pred)
dt_precision = precision_score(y_test, dt_pred, pos_label=1)
dt_recall = recall_score(y_test, dt_pred, pos_label=1)
dt_f1 = f1_score(y_test, dt_pred, pos_label=1)

svm_accuracy = accuracy_score(y_test, svm_pred)
svm_precision = precision_score(y_test, svm_pred, pos_label=1)
svm_recall = recall_score(y_test, svm_pred, pos_label=1)
svm_f1 = f1_score(y_test, svm_pred, pos_label=1)

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred, pos_label=1)
rf_recall = recall_score(y_test, rf_pred, pos_label=1)
rf_f1 = f1_score(y_test, rf_pred, pos_label=1)

print(df.head()) #print the first 5 rows.
print(df.shape) #print (number of rows, number of columns)

print("\nColumn Names:") 
print(df.columns) #tells us all the features available.

print("\nData Types:")
print(df.dtypes) #tells us what type of data each column contains.

print("\nResult Values:")
print(df["Result"].unique()) #print the unique values in the "Result" column.

print("\nx shape:", x.shape)
print("y shape:", y.shape)

print("\nClass Distribution:")
print(y.value_counts())

print("\nTraining data shape:", x_train.shape) 
print("Testing data shape:", x_test.shape)

print("\nTraining labels:", y_train.shape) 
print("Testing labels:", y_test.shape)

print("\nFirst 10 Predictions:")
print(y_pred[:10])

print("\nActual Values:")
print(y_test.iloc[:10].values)
      
print("\nLogistic Regression Results:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)

print("\nDecision Tree Results:")
print("Accuracy :", dt_accuracy)
print("Precision :", dt_precision)
print("Recall :", dt_recall)
print("F1-Score :", dt_f1)

print("\nSVM Results:")
print("Accuracy :", svm_accuracy)
print("Precision :", svm_precision)
print("Recall :", svm_recall)
print("F1-Score :", svm_f1)

print("\nRandom Forest Results:")
print("Accuracy :", rf_accuracy)
print("Precision :", rf_precision)
print("Recall :", rf_recall)
print("F1-Score :", rf_f1)

print("\nRandom Forest Confusion Matrix:")
print(cm)

print("\nPhishing Class (-1) Results:")
print("Precision:", phishing_precision)
print("Recall   :", phishing_recall)
print("F1-Score :", phishing_f1)

print("\nSelected 10 Features:")
print(x_10.columns)

print("\nx_10 Shape:")
print(x_10.shape)

print("\nBest model saved successfully!")