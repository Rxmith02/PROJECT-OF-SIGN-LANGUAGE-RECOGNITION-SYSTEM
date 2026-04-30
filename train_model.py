import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

df = pd.read_csv("dataset.csv")

X = df.drop("label", axis=1)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=300)
model.fit(X_train, y_train)

acc = model.score(X_test, y_test)
print("✅ Model trained with accuracy:", round(acc * 100, 2), "%")

with open("gesture_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Saved gesture_model.pkl")