import pandas as pd

comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest"
    ],
    "Accuracy": [
        0.77,
        0.85
    ],
    "Recall_Attrition": [
        0.64,
        0.17
    ]
})

print(comparison)

comparison.to_csv(
    "model_comparison_results.csv",
    index=False
)

print("\nModel comparison saved.")