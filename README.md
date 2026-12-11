# Customer Churn Prediction

## About the Project

Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a service based on customer-related information.

The project uses customer data to build a predictive model and provides a Streamlit web application where users can enter customer details and obtain churn predictions.

## Dataset

- Dataset: Customer Churn Dataset
- Total Records: 7,043
- Total Features: 21
- Target Variable: `Churn`

The dataset contains customer information such as:
- Customer demographics
- Account information
- Internet and phone services
- Contract details
- Payment methods
- Monthly and total charges

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Pickle
- Jupyter Notebook

## Project Structure

```text
customer-churn-prediction/
│
├── app.py
├── churn_model.pkl
├── scaler.pkl
├── feature_columns.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Machine Learning Workflow

1. Dataset loading
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature preparation
5. Model training
6. Model saving using Pickle
7. Streamlit application development
8. Customer churn prediction

## Application Features

- Interactive customer information input
- Machine Learning-based churn prediction
- Prediction results displayed through a Streamlit interface

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/meenakshiguthula/Customer_Churn_Prediction.git
```

**2. Navigate to the project directory**

```bash
cd Customer_Churn_Prediction
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

## Project Objective

The objective of this project is to explore how Machine Learning can be applied to customer churn prediction and how predictive models can be integrated into an interactive web application.

## Author
Guthula Meenakshi

