# Employee Attrition Prediction & Risk Scoring

## Project Overview

This project uses machine learning and data analytics to predict employee attrition, generate employee-level risk scores, and explore factors associated with employee turnover.

An interactive Streamlit dashboard allows users to analyze attrition risk across departments, job roles, and individual employee records.

## Project Objectives

- Analyze employee attrition patterns.
- Perform exploratory data analysis (EDA).
- Identify factors associated with employee attrition.
- Engineer additional features for machine learning.
- Train and compare classification models.
- Generate employee-level attrition risk scores.
- Categorize employees into risk groups.
- Develop an interactive analytics dashboard.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Plotly
- Streamlit
- VS Code

## Project Workflow

### 1. Exploratory Data Analysis

Explored the dataset to understand employee characteristics, attrition distributions, and relationships between workplace factors and attrition.

### 2. Feature Engineering

Created additional variables, including:

- IncomeExperienceRatio
- PromotionDelay
- EngagementScore
- WorkloadStressFlag

### 3. Machine Learning

Developed classification models for employee attrition prediction.

Compared model performance using evaluation metrics and generated predictions for further analysis.

### 4. Attrition Risk Scoring

Generated employee-level attrition probabilities and assigned risk categories:

- Low Risk
- Medium Risk
- High Risk

Risk scores represent model predictions, not guaranteed employee outcomes.

### 5. Feature Importance Analysis

Analyzed feature importance to identify variables that contribute to model predictions.

Created a visualization displaying the top 10 important features.

### 6. Interactive Streamlit Dashboard

Developed a dashboard containing:

- Department Filter
- Job Role Filter
- Minimum Attrition Risk Slider
- Risk Category Distribution
- High-Risk Employee Count
- Department-wise Risk Analysis
- Attrition Probability Distribution
- Employee Risk Profile
- Potential Risk Indicators
- Feature Importance Visualization

## Project Files

| File | Description |
|------|-------------|
| eda.py | Exploratory data analysis |
| eda_insights.txt | EDA insights |
| feature_engineering.py | Feature engineering |
| train_model.py | Initial model training |
| random_forest_model.py | Random Forest model |
| model_comparison.py | Model comparison |
| risk_scoring.py | Employee risk-score generation |
| streamlit_app.py | Interactive dashboard |
| employee_attrition_features.csv | Engineered features |
| employee_attrition_risk_scores.csv | Employee risk scores |
| feature_importance.csv | Feature importance results |
| model_comparison_results.csv | Model comparison results |

## Running the Dashboard

Install the required Python libraries and run:

```bash
python -m streamlit run streamlit_app.py
```

## Key Insights

The dashboard supports:

1. Identifying employees with elevated predicted attrition risk.
2. Comparing attrition risk across departments and job roles.
3. Exploring model-generated employee risk probabilities.
4. Examining important predictive features.
5. Understanding employee risk profiles through interactive visualizations.

## Limitations

- Predictions depend on the quality and representativeness of the dataset.
- High attrition probability does not guarantee that an employee will leave.
- Feature importance does not establish causation.
- Risk indicators are descriptive and should not be interpreted as verified explanations.
- Model predictions should not be used as the sole basis for employment decisions.

## Future Improvements

- Model explainability enhancements.
- Additional model evaluation and validation.
- Improved dashboard visualizations.
- Responsible AI and fairness assessments.
- Model monitoring and performance tracking.

## Conclusion

This educational portfolio project demonstrates an end-to-end machine learning workflow combining exploratory data analysis, feature engineering, predictive modeling, risk scoring, and interactive dashboard development.

The project illustrates how predictive analytics can help explore workforce attrition patterns while emphasizing responsible interpretation of machine learning predictions.