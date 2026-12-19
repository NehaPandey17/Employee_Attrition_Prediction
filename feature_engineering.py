import pandas as pd

# Load dataset
df = pd.read_csv("Palo Alto Networks.csv")

# Income-to-Experience Ratio
df["IncomeExperienceRatio"] = (
    df["MonthlyIncome"] /
    (df["TotalWorkingYears"] + 1)
)

# Promotion Delay Indicator
df["PromotionDelay"] = (
    df["YearsSinceLastPromotion"] > 3
).astype(int)

# Engagement Composite Score
df["EngagementScore"] = (
    df["JobInvolvement"] +
    df["JobSatisfaction"] +
    df["EnvironmentSatisfaction"] +
    df["RelationshipSatisfaction"]
)

# Workload Stress Flag
df["WorkloadStressFlag"] = (
    (df["OverTime"] == "Yes")
).astype(int)

print(df[[
    "IncomeExperienceRatio",
    "PromotionDelay",
    "EngagementScore",
    "WorkloadStressFlag"
]].head())

# Save processed dataset
df.to_csv("employee_attrition_features.csv", index=False)

print("Feature engineering completed successfully.")