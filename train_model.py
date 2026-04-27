import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("data/crm_dataset.csv")

print("Dataset Loaded Successfully")
print(df.head())

# Encode categorical columns
industry_encoder = LabelEncoder()
lead_source_encoder = LabelEncoder()
plan_encoder = LabelEncoder()

df["industry"] = industry_encoder.fit_transform(df["industry"])
df["lead_source"] = lead_source_encoder.fit_transform(df["lead_source"])
df["plan_type"] = plan_encoder.fit_transform(df["plan_type"])

# Features for lead conversion prediction
X = df[
    [
        "industry",
        "annual_spend",
        "interactions",
        "lead_source",
        "contract_value",
        "complaints",
        "customer_tenure",
        "plan_type"
    ]
]

# Target column
y = df["converted"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "models/lead_scoring_model.pkl")

# Save encoders
joblib.dump(industry_encoder, "models/industry_encoder.pkl")
joblib.dump(lead_source_encoder, "models/lead_source_encoder.pkl")
joblib.dump(plan_encoder, "models/plan_encoder.pkl")

print("Lead scoring model saved successfully!")