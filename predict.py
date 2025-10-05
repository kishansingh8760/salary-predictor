from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd
import joblib

# Load your dataset
df = pd.read_csv("dataset.csv")

# Features and target
X = df[["cgpa", "tier", "internships", "projects"]]
y = df["salary"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "salary_predictor.pkl")
print("✅ Model trained and saved!")
