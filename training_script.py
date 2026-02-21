import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import os

np.random.seed(42)

def generate_data(n_samples=5000):
    data = {}
    
    data['age'] = np.random.randint(1, 31, n_samples)
    data['load_percent'] = np.random.uniform(10, 100, n_samples)
    data['temperature_c'] = np.random.normal(65, 15, n_samples)
    data['vibration_level'] = np.random.exponential(2, n_samples)
    data['operating_hours'] = np.random.randint(100, 5000, n_samples)
    data['maintenance_interval_days'] = np.random.choice([30, 60, 90, 180], n_samples)
    data['days_since_last_maintenance'] = np.random.randint(0, 200, n_samples)
    data['site_category'] = np.random.choice(['Factory A', 'Factory B', 'Warehouse', 'Data Center', 'Refinery'], n_samples)
    data['equipment_type'] = np.random.choice(['Pump', 'Motor', 'Compressor', 'Conveyor', 'Generator'], n_samples)
    data['manufacturer_quality'] = np.random.choice(['Low', 'Medium', 'High'], n_samples)
    data['failure_count_history'] = np.random.poisson(1.5, n_samples)
    data['ambient_humidity'] = np.random.uniform(20, 90, n_samples)
    
    df = pd.DataFrame(data)
    
    risk_score = (
        df['age'] * 0.8 +
        df['load_percent'] * 0.15 +
        (df['temperature_c'] - 65).abs() * 0.3 +
        df['vibration_level'] * 2 +
        df['days_since_last_maintenance'] * 0.5 +
        df['failure_count_history'] * 3 +
        (df['operating_hours'] / 500) * 0.2
    )
    
    risk_score += df['site_category'].map({'Refinery': 8, 'Factory A': 5, 'Factory B': 4, 'Data Center': 3, 'Warehouse': 2})
    risk_score += df['equipment_type'].map({'Compressor': 5, 'Pump': 4, 'Motor': 3, 'Generator': 3, 'Conveyor': 2})
    risk_score += df['manufacturer_quality'].map({'Low': 5, 'Medium': 2, 'High': 0})
    
    failure_prob = 1 / (1 + np.exp(-(risk_score - 25) / 10))
    df['failure_within_90_days'] = (np.random.random(n_samples) < failure_prob).astype(int)
    
    return df

print("Generating synthetic data...")
df = generate_data(5000)
print(f"Dataset shape: {df.shape}")
print(f"Failure rate: {df['failure_within_90_days'].mean():.2%}")

categorical_cols = ['site_category', 'equipment_type', 'manufacturer_quality']
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

feature_cols = [c for c in df.columns if c != 'failure_within_90_days']
X = df[feature_cols]
y = df['failure_within_90_days']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("\nTraining Gradient Boosting model...")
model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\nModel Evaluation:")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/failure_model.pkl')
joblib.dump(label_encoders, 'models/label_encoders.pkl')
joblib.dump(feature_cols, 'models/feature_cols.pkl')

print("\nModel saved to models/failure_model.pkl")
print(f"Features: {feature_cols}")
