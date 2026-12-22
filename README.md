# Customer Churn Prediction System Using Python and Machine Learning

A beginner-friendly data science project that predicts whether a telecom customer is likely to leave the company, and finds out which customer details are linked to leaving.

**Author:** Anushka Tamrakar
**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn (built in Google Colab)

---

## 1. Project Overview

**Customer churn** means a customer stops using a company's service. Losing customers is expensive, and it usually costs more to find a new customer than to keep an existing one.

In this project I:

- explored data from 7,043 telecom customers,
- found patterns linked to customers leaving,
- trained machine learning models to predict who might leave,
- compared the models fairly, and
- built a small function that predicts churn for a new customer.

## 2. Problem Statement

Using a customer's personal details, account information and the services they use, can we predict whether they will leave? And which customer details are most linked to leaving?

## 3. Objectives

- Understand customer churn and why it matters to a business.
- Clean the data and prepare it for machine learning.
- Explore the data and show important patterns with charts.
- Build and compare three models: Logistic Regression, Decision Tree and Random Forest.
- Judge the models using accuracy, precision, recall, F1-score and confusion matrices.
- Find the features that matter most for the predictions.
- Create a function that predicts churn for one new customer.

## 4. Dataset

- **Name:** Telco Customer Churn (available on Kaggle)
- **Size:** 7,043 customers and 21 columns
- **Target column:** `Churn` (Yes = the customer left, No = the customer stayed)

The columns fall into three groups:

| Group | Columns |
|---|---|
| Customer details | gender, SeniorCitizen, Partner, Dependents |
| Account information | tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges |
| Services used | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |

**Class imbalance:** 5,174 customers stayed (73.5%) and 1,869 left (26.5%). This matters a lot for how the models are judged (see the results below).

## 5. Workflow

1. **Load and understand the data:** check the shape, data types, missing values and duplicates.
2. **Clean the data:**
   - `TotalCharges` was stored as text. It had 11 blank values, all for brand-new customers with tenure 0 who had not been billed yet. I converted the column to numbers and filled these blanks with 0.
   - Removed `customerID`, because it is only a label.
   - Changed `Churn` from Yes/No into 1/0.
3. **Explore the data (EDA):** six analyses with charts (overall churn, gender, contract type, tenure, monthly charges, payment method).
4. **Prepare for modelling:** split the data into 80% training and 20% testing. Then scaled the number columns and one-hot encoded the text columns inside a scikit-learn Pipeline, so no information leaks from the test set.
5. **Train three models:** Logistic Regression, Decision Tree and Random Forest.
6. **Evaluate and compare** the models on the test set.
7. **Test a fix for low recall** using `class_weight='balanced'`.
8. **Find the most important features** using the Random Forest.
9. **Build a prediction function** that uses the final model.

## 6. Key Findings from the Data

- **Contract type shows the strongest pattern.** Churn was 42.7% for month-to-month contracts, 11.3% for one-year contracts and 2.8% for two-year contracts.
- **New customers leave more often.** Customers who left had a median tenure of 10 months. Customers who stayed had a median of 38 months.
- **Customers who left paid more per month.** The median was $79.60 for churned customers and $64.40 for customers who stayed.
- **Payment method matters.** Electronic check users churned at 45.3%. The other three payment methods were between 15.2% and 19.1%. This was still true when comparing customers on the same type of contract.
- **Gender made almost no difference.** Female customers churned at 26.9% and male customers at 26.2%.

![Churn by contract type](images/contract_churn.png)
![Tenure distribution by churn](images/tenure_churn.png)

> These are patterns in the data. They do not prove that a feature causes customers to leave.

## 7. Model Results

All results are measured on the test set: 1,409 customers, of whom 374 actually left. Churn is the "positive" class.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 0.806 | 0.657 | 0.559 | 0.604 |
| Decision Tree (max depth 5) | 0.798 | 0.635 | 0.567 | 0.599 |
| Random Forest (100 trees, max depth 8) | 0.801 | 0.667 | 0.503 | 0.573 |
| **Logistic Regression (balanced)** | 0.738 | 0.504 | **0.783** | **0.614** |

![Confusion matrices](images/confusion_matrices.png)

### What the numbers mean

- **Accuracy** is the share of all predictions that were right. If a model said "this customer will stay" for everyone, it would still be right 73.5% of the time, so accuracy alone is misleading here.
- **Precision:** of the customers the model said would leave, how many really left?
- **Recall:** of the customers who really left, how many did the model find?
- **F1-score:** one number that balances precision and recall.

### Final model: Logistic Regression with `class_weight='balanced'`

The first three models caught only about half of the customers who left (recall between 0.50 and 0.57). I retrained Logistic Regression with `class_weight='balanced'`, which tells the model that missing a customer who leaves is more costly than a false alarm.

| | Original | Balanced |
|---|---|---|
| Customers who left that were found | 209 of 374 | 293 of 374 |
| Customers who left that were missed | 165 | 81 |
| False alarms | 109 | 288 |
| Accuracy | 0.806 | 0.738 |

The balanced model found 84 more customers who left, but it also raised 179 more false alarms, and its accuracy went down. I chose it because finding customers who may leave was the main goal of the project. Whether the extra false alarms are worth it depends on how much a retention offer costs compared with losing a customer.

## 8. Most Important Features

The Random Forest relied most on: tenure, month-to-month contract, TotalCharges, MonthlyCharges, no online security, electronic check payment, fiber optic internet and no tech support. Gender did not appear in the top 15.

![Top 15 feature importances](images/feature_importance.png)

Feature importance shows what the model used to make predictions. It does **not** show that a feature causes churn, and it does not show which direction the effect goes.

## 9. Prediction Function

`predict_churn(customer)` takes a dictionary with one customer's details and prints the prediction and the churn probability. It uses the same trained pipeline, so the new customer is scaled and encoded the same way as the training data. It also checks that text values match the categories seen in training.

```python
customer = {
    'gender': 'Female', 'SeniorCitizen': 0, 'Partner': 'No', 'Dependents': 'No',
    'tenure': 2, 'PhoneService': 'Yes', 'MultipleLines': 'No',
    'InternetService': 'Fiber optic', 'OnlineSecurity': 'No', 'OnlineBackup': 'No',
    'DeviceProtection': 'No', 'TechSupport': 'No', 'StreamingTV': 'No',
    'StreamingMovies': 'No', 'Contract': 'Month-to-month', 'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check', 'MonthlyCharges': 75.0, 'TotalCharges': 150.0
}

predict_churn(customer)
# Prediction: LIKELY TO CHURN (probability 84.2%)
```

## 10. Limitations

- Only 26.5% of customers left, so models lean toward predicting "stay". Even the final model misses about 22% of customers who leave, and about half of the customers it flags would have stayed.
- Results come from one train/test split. I compared model versions on the test set, so the numbers may be slightly optimistic.
- Model settings were chosen by hand and not tuned, and the default 0.5 cutoff was used.
- The data is a single snapshot in time, so it cannot show how customer behaviour changes.
- The prediction function does not check whether combinations of inputs make sense (for example, "no internet service" together with "online security: yes").
- All findings show links in the data, not causes.

## 11. Future Improvements

- Use cross-validation to get more reliable results.
- Tune model settings (for example with GridSearchCV).
- Choose the prediction cutoff using the real cost of a missed customer versus a wasted retention offer.
- Try other models, such as gradient boosting.
- Save the trained model and turn the prediction function into a simple web app.

## 12. Project Structure

```
customer-churn-prediction/
├── notebook/
│   └── customer-churn-prediction.ipynb
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── images/
│   ├── contract_churn.png
│   ├── tenure_churn.png
│   ├── confusion_matrices.png
│   └── feature_importance.png
├── README.md
├── requirements.txt
└── .gitignore
```

## 13. How to Run the Notebook

### Option A: Google Colab 

1. Upload `notebook/customer-churn-prediction.ipynb` to [Google Colab](https://colab.research.google.com/) (File → Upload notebook).
2. Put the CSV file in a folder in your Google Drive.
3. In the notebook, change the `file_path` line so it points to your CSV in Drive. For example: `/content/drive/MyDrive/Churn Project/WA_Fn-UseC_-Telco-Customer-Churn.csv`
4. Click **Runtime → Run all** and allow Drive access when asked.

### Option B: On your own computer

1. Install Python 3.
2. Download or clone this repository.
3. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
4. Start Jupyter:
   ```
   jupyter notebook
   ```
5. Open `notebook/customer-churn-prediction.ipynb`. Remove the Google Drive mounting cell and change `file_path` to `../data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.
6. Run all cells from top to bottom.

## 14. What I Learned

- How to spot hidden data problems (blank values that look like text).
- Why accuracy can be misleading when one group is much larger than the other.
- How pipelines prevent data leakage.
- How overfitting looks in practice (an unrestricted tree scored 0.998 on training data but only 0.728 on test data).
- That a higher-scoring model is not always the most useful one, because the right metric depends on the business goal.

## License

This project's code is available under the MIT License. The dataset belongs to its original authors; see its Kaggle page for terms of use.
