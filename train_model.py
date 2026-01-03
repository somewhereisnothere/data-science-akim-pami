import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

# Load data
df = pd.read_csv('bmi.csv', index_col=0)

# Handle duplicates
df = df.drop_duplicates()

# Encode 'Jenis Kelamin'
jk_encoder = LabelEncoder()
df['Jenis Kelamin'] = jk_encoder.fit_transform(df['Jenis Kelamin'])

# Pisahkan fitur dan target
X = df.drop(columns=['Label'])
y = df['Label']

# Standardisasi
scaler = StandardScaler()
scaler.fit(X)
X_scaled = scaler.transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train model
clf = DecisionTreeClassifier()
clf.fit(X_train, y_train)

# Save model dan preprocessing objects
joblib.dump(clf, 'model_dt.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(jk_encoder, 'jk_encoder.pkl')

print("Model dan preprocessing objects berhasil disimpan!")
print(f"Akurasi model: {clf.score(X_test, y_test)*100:.2f}%")