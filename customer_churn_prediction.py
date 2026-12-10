
# ==========================================
# CUSTOMER CHURN PREDICTION
# Machine Learning Project
# Dataset: IBM Telco Customer Churn (Kaggle)
# ==========================================


# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SklearnPipeline

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay
)


# STEP 2: LOAD DATASET

print("CUSTOMER CHURN PREDICTION PROJECT")

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


# STEP 3: DATA CLEANING

# Remove Customer ID because it is not useful
# for predicting customer behaviour

df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges into numeric format

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Replace blank TotalCharges values with 0

df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Convert Churn into numerical values
# Yes = 1
# No = 0

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

print("\nDataset After Cleaning:")
print(df.head())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())


# STEP 4: EXPLORATORY DATA ANALYSIS (EDA)

# Check how many customers left and stayed

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Churn"
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = Stayed, 1 = Left)")
plt.ylabel("Number of Customers")

plt.savefig("churn_distribution.png")
plt.show()
plt.close()


# Monthly Charges vs Churn

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Churn (0 = Stayed, 1 = Left)")
plt.ylabel("Monthly Charges")

plt.savefig("monthly_charges.png")
plt.show()
plt.close()


# STEP 5: SEPARATE FEATURES AND TARGET

# X contains input features
# y contains the output we want to predict

X = df.drop("Churn", axis=1)

y = df["Churn"]

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())


# STEP 6: IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS

numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]

print("\nNumerical Features:")
print(numeric_features)

print("\nCategorical Features:")
print(categorical_features)


# STEP 7: DATA PREPROCESSING

# Numerical data preprocessing

numeric_transformer = SklearnPipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# Categorical data preprocessing

categorical_transformer = SklearnPipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# Combine numerical and categorical preprocessing

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# STEP 8: SPLIT DATASET INTO TRAINING AND TESTING

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)


# STEP 9: CREATE MACHINE LEARNING MODELS

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        random_state=42
    )

}


# Store model results

results = []

trained_models = {}


# STEP 10: TRAIN AND EVALUATE MODELS

for name, model in models.items():

    print("\n================================")
    print("TRAINING:", name)
    print("================================")

    # Create complete pipeline
    # Preprocessing -> SMOTE -> Model

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("classifier", model)
        ]
    )

    # Train the model

    pipeline.fit(X_train, y_train)

    # Make predictions

    y_pred = pipeline.predict(X_test)

    # Calculate prediction probabilities

    y_probability = pipeline.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        y_probability
    )

    # Display model performance

    print("\nAccuracy:", round(accuracy * 100, 2), "%")

    print("Precision:", round(precision, 3))

    print("Recall:", round(recall, 3))

    print("F1 Score:", round(f1, 3))

    print("ROC-AUC:", round(auc, 3))

    # Classification Report

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Stayed", "Left"],
            zero_division=0
        )
    )

    # Store results

    results.append({

        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc

    })

    trained_models[name] = pipeline


    # STEP 11: CONFUSION MATRIX

    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Stayed", "Left"]
    )

    display.plot(cmap="Blues")

    plt.title(name + " - Confusion Matrix")

    plt.savefig(
        name.replace(" ", "_") + "_confusion_matrix.png"
    )

    plt.show()
    plt.close()


    # STEP 12: ROC CURVE

    RocCurveDisplay.from_predictions(
        y_test,
        y_probability,
        name=name
    )

    plt.title(name + " - ROC Curve")

    plt.savefig(
        name.replace(" ", "_") + "_roc_curve.png"
    )

    plt.show()
    plt.close()


# STEP 13: COMPARE BOTH MODELS

results_df = pd.DataFrame(results)

print("\n================================")
print("FINAL MODEL COMPARISON")
print("================================")

print(results_df.to_string(index=False))


# Save model comparison results

results_df.to_csv(
    "model_comparison.csv",
    index=False
)


# STEP 14: VISUALIZE MODEL ACCURACY

plt.figure(figsize=(8, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")

plt.xlabel("Machine Learning Models")

plt.ylabel("Accuracy")

plt.ylim(0, 1)

plt.savefig("model_accuracy_comparison.png")

plt.show()
plt.close()


# STEP 15: PREDICT CUSTOMER CHURN

# Select one customer from testing data

sample_customer = X_test.iloc[[0]]

# Use Logistic Regression for prediction

prediction = trained_models[
    "Logistic Regression"
].predict(sample_customer)

probability = trained_models[
    "Logistic Regression"
].predict_proba(sample_customer)[0][1]


print("\n================================")
print("CUSTOMER CHURN PREDICTION")
print("================================")

if prediction[0] == 1:

    print("Prediction: Customer is likely to leave.")

else:

    print("Prediction: Customer is likely to stay.")

print(
    "Churn Probability:",
    round(probability * 100, 2),
    "%"
)


# STEP 16: PROJECT COMPLETED

print("\n================================")
print("PROJECT COMPLETED SUCCESSFULLY!")
print("================================")
