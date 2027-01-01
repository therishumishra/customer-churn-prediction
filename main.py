import pandas as pd

# Load our dataset
df = pd.read_csv("churn_data.csv")

# Display dataset information
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Customers:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# Count customers who left and stayed
print("\nCustomer Churn Count:")
print(df["Churn"].value_counts())

# Calculate churn percentage
churn_rate = (df["Churn"] == "Yes").mean() * 100

print("\nCustomer Churn Rate:", round(churn_rate, 2), "%")

print("\nChurn by Contract Type:")

contract_churn = df.groupby("Contract")["Churn"].value_counts()

print(contract_churn)

print("\nChurn Percentage by Contract:")

contract_percentage = df.groupby("Contract")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
)

print(contract_percentage.round(2))
#graph

import matplotlib.pyplot as plt

contract_percentage.plot(kind="bar", color="skyblue")

plt.title("Customer Churn by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Percentage (%)")

plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Calculate churn rate by contract
contract_rate = df.groupby("Contract")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
)

print("\nChurn Rate by Contract:")
print(contract_rate)

# Create graph
contract_rate.plot(kind="bar", figsize=(7, 5))

plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

#monthly charge vs customer churn

print("\nAverage Monthly Charges by Churn:")

charges = df.groupby("Churn")["MonthlyCharges"].mean()

print(charges)

charges.plot(kind="bar", figsize=(7, 5))

plt.title("Average Monthly Charges vs Customer Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Average Monthly Charges")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check dataset information
print("\nDataset Information:")
print(df.info())

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

print("Missing TotalCharges:", df["TotalCharges"].isnull().sum())

#handling missing values

median_value = df["TotalCharges"].median()

df["TotalCharges"] = df["TotalCharges"].fillna(median_value)

print("Missing values after cleaning:")
print(df["TotalCharges"].isnull().sum())

#cleaned dataset verification

print("\nFinal Dataset Information:")
print(df.info())

print("\nMissing Values in All Columns:")
print(df.isnull().sum())


# Separate input and output columns

X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]

print("Input data shape:", X.shape)
print("Output data shape:", y.shape)


# Convert categorical columns into numerical columns

X = pd.get_dummies(X, drop_first=True, dtype=int)

print("Shape after encoding:", X.shape)
print(X.head())


# Convert Churn into numerical values

y = y.map({"No": 0, "Yes": 1})

print("Churn values after conversion:")
print(y.value_counts())


from sklearn.model_selection import train_test_split

# Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)



from sklearn.preprocessing import StandardScaler

# Create scaler
scaler = StandardScaler()

# Fit on training data and transform it
X_train_scaled = scaler.fit_transform(X_train)

# Transform testing data
X_test_scaled = scaler.transform(X_test)

print("Training data after scaling:", X_train_scaled.shape)
print("Testing data after scaling:", X_test_scaled.shape)



from sklearn.linear_model import LogisticRegression

# Create the model
model = LogisticRegression(
    class_weight="balanced",
    max_iter=3000
)

# Train the model
model.fit(X_train_scaled, y_train)

print("Model trained successfully!")



# Make predictions using testing data

y_pred = model.predict(X_test_scaled)

print("First 10 actual values:")
print(y_test.iloc[:10].values)

print("\nFirst 10 predicted values:")
print(y_pred[:10])

#calculating model accuracy

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")



from sklearn.metrics import classification_report

print("Classification Report:")
print(classification_report(y_test, y_pred))



from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Stay", "Churn"]
)

display.plot(cmap="Blues")

plt.title("Customer Churn Confusion Matrix")
plt.show()



from sklearn.metrics import roc_auc_score

# Calculate ROC-AUC score
y_prob = model.predict_proba(X_test_scaled)[:, 1]

roc_auc = roc_auc_score(y_test, y_prob)

print("ROC-AUC Score:", roc_auc)



import joblib

# Save trained model
joblib.dump(model, "churn_model.pkl")

print("Model saved successfully!")



# Save scaler
joblib.dump(scaler, "churn_scaler.pkl")

# Save feature names
joblib.dump(X.columns.tolist(), "feature_names.pkl")

print("Scaler saved successfully!")
print("Feature names saved successfully!")