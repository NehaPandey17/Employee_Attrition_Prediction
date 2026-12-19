import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Load data
df = pd.read_csv("employee_attrition_features.csv")

X = df.drop("Attrition", axis=1)
y = df["Attrition"]

categorical_cols = X.select_dtypes(include=["object"]).columns
numerical_cols = X.select_dtypes(exclude=["object"]).columns

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

model.fit(X, y)

# Attrition probability
probabilities = model.predict_proba(X)[:, 1]

df["AttritionProbability"] = probabilities

def risk_category(prob):
    if prob < 0.30:
        return "Low Risk"
    elif prob < 0.60:
        return "Medium Risk"
    else:
        return "High Risk"

df["RiskCategory"] = df["AttritionProbability"].apply(risk_category)

print(
    df[[
        "AttritionProbability",
        "RiskCategory"
    ]].head()
)

df.to_csv(
    "employee_attrition_risk_scores.csv",
    index=False
)

print("Risk scores generated successfully.")