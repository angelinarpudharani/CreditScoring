import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# Load dataset
data = pd.read_csv(r"C:\Users\angel\OneDrive\Desktop\task\Task1\dataset.csv")

# Remove unwanted column
data = data.drop("Unnamed: 0", axis=1)

# Fill missing values
data["Saving accounts"] = data["Saving accounts"].fillna("unknown")
data["Checking account"] = data["Checking account"].fillna("unknown")

# Convert categorical columns into numeric values
label = LabelEncoder()

categorical_columns = [
    "Sex",
    "Housing",
    "Saving accounts",
    "Checking account",
    "Purpose",
    "Risk"
]

for col in categorical_columns:
    data[col] = label.fit_transform(data[col])

# Split features and target
X = data.drop("Risk", axis=1)
y = data["Risk"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict
pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, pred)
print("Accuracy:", accuracy)

# Classification Report
print(classification_report(y_test, pred))

# ROC-AUC Score
probabilities = model.predict_proba(X_test)[:, 1]
roc_score = roc_auc_score(y_test, probabilities)
print("ROC-AUC Score:", roc_score)