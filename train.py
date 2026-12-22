"""Loads the data, cleans it, trains the model and saves it."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load
df = pd.read_csv("students.csv")
print(df.head())
print("\nMissing values:\n", df.isnull().sum())

# 2. Split into inputs (X) and answer (y)
X = df.drop(columns="placed")
y = df["placed"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Fill missing values, scale, then train
model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(),
)
model.fit(X_train, y_train)

# 4. Test on data the model has not seen
pred = model.predict(X_test)
print("\nAccuracy:", round(accuracy_score(y_test, pred), 3))
print("Baseline (always guess the common class):",
      round(y_test.value_counts(normalize=True).max(), 3))
print(classification_report(y_test, pred))

# 5. Charts
sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.close()

weights = pd.Series(model[-1].coef_[0], index=X.columns).sort_values()
weights.plot(kind="barh", title="What affects placement")
plt.tight_layout()
plt.savefig("feature_weights.png")
print(weights)

# 6. Save
joblib.dump(model, "model.pkl")
print("Saved model.pkl")
