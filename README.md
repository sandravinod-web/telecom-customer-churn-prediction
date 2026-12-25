# Telecom Customer Churn Prediction

Predicts which telecom customers are likely to leave, with an interactive Streamlit app.

**Question:** Which customers are likely to churn, so the company can act early?

**Tools:** Python, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, Streamlit, Plotly

## Screenshots

### Dashboard
![Churn dashboard](images/dashboard.png)

### High-risk customer
![Prediction: likely to churn](images/prediction_churn.png)

### Low-risk customer
![Prediction: likely to stay](images/prediction_stay.png)

## Method
- Cleaned the data and one-hot encoded the categorical columns.
- Fitted scaling and SMOTE on training data only, using a pipeline.
- Compared Logistic Regression, KNN, Naive Bayes, Decision Tree and Random Forest with GridSearchCV.
- Selected Random Forest by cross-validation F1 (very close to Logistic Regression).

## Results (test set, Random Forest)
- Recall: 0.75
- Precision: 0.53
- F1: 0.62
- Accuracy: 0.76

## App features
- Dashboard with filters, summary cards and churn charts.
- Churn risk score for a single customer.
- Suggested retention actions (simple business rules, not model output).

## Dataset
[Telco Customer Churn (IBM)](https://github.com/IBM/telco-customer-churn-on-icp4d), 7,043 customers.

## How to run
1. `pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib streamlit plotly jupyter`
2. Download the Telco churn CSV from the Dataset link above, name it `Telco-Customer-Churn.csv` and put it in this folder.
3. Run all cells in `churn_prediction.ipynb` (this creates `churn_model.pkl`).
4. `streamlit run app.py`
