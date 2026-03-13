import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# Load your recorded gesture CSV
df = pd.read_csv("gesture_samples.csv")

# Split into features (X) and labels (y)
X = df.drop("label", axis=1)
y = df["label"]

# Split into train/test (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the model
clf = RandomForestClassifier()
clf.fit(X_train, y_train)

# Evaluate it
y_pred = clf.predict(X_test)
print("🔍 Classification Report:\n")
print(classification_report(y_test, y_pred))

# Save the trained model
joblib.dump(clf, "gesture_model.pkl")
print("\n✅ Model saved as 'gesture_model.pkl'")
