# Customer Churn Prediction System

A machine-learning web application that predicts whether a telecom customer is likely to leave the company.

## Project Overview

Customer churn is when a customer stops using a company’s service. This project uses customer information such as contract type, tenure, monthly charges, internet service, and payment method to predict customer churn.

## Features

- Data cleaning and preprocessing
- Exploratory Data Analysis
- Customer churn visualizations
- Logistic Regression model
- Random Forest model
- Model evaluation using Accuracy, Precision, Recall, F1-score, and ROC-AUC
- Streamlit web application for churn prediction

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Google Colab

## Dataset

IBM Telco Customer Churn dataset.

The dataset contains customer details such as tenure, monthly charges, contract type, payment method, services used, and churn status.

## How to Run the Project

1. Download or clone this repository.
2. Open the project folder in VS Code.
3. Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## Project Files

```text
Customer_Churn_Prediction.ipynb  - Data analysis and machine-learning notebook
app.py                           - Streamlit web application
customer_churn_model.pkl         - Saved trained machine-learning model
requirements.txt                 - Required Python libraries
```

## Author

P.Nanda kishore

B.Tech Data Science Student
