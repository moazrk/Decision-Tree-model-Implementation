import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

# Target column
target_column = "Survived"

# Drop unnecessary columns (Name, Ticket, Cabin, PassengerId)
df = df.drop(["Name", "Ticket", "Cabin", "PassengerId"], axis=1)

# Encode categorical columns
label_encoders = {}
for col in df.columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le


# Handle missing values (fill with mean)
df = df.fillna(df.mean())

# Features & target
X = df.drop(target_column, axis=1)
y = df[target_column]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Decision Tree
model = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
model.fit(X_train, y_train)

# Save model & encoders
os.makedirs("model", exist_ok=True)
joblib.dump((model, X.columns, label_encoders), "model/decision_tree_model.pkl")

# Print accuracy
print("✅ Model saved to model/decision_tree_model.pkl")
print(f"Training Accuracy: {model.score(X_train, y_train):.2f}")
print(f"Test Accuracy: {model.score(X_test, y_test):.2f}")
