# Iris Flower Classification using Machine Learning
# Author: Shubham Limbarkar

# 1. Import Required Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import kagglehub

# 2. Download & Load Dataset
path = kagglehub.dataset_download("saurabh00007/iriscsv")
print("Dataset downloaded at:", path)

df = pd.read_csv(path + "/Iris.csv")

# 3. Data Preprocessing
# Drop unnecessary column
df.drop(columns=["Id"], inplace=True)

# Separate features and target
X = df.drop("Species", axis=1)
y = df["Species"]

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Model Training
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 6. Model Prediction
y_pred = model.predict(X_test)

# 7. Model Evaluation
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# 8. Sample Prediction
sample_data = [[5.1, 3.5, 1.4, 0.2]]
prediction = model.predict(sample_data)
print("\nSample Prediction:", prediction)
