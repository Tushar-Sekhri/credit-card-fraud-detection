# CREDIT CARD FRAUD DETECTION SYSTEM

An end-to-end Machine Learning based Credit Card Fraud Detection System with a Streamlit web application that allows:

💠 Single transaction prediction

💠 Batch CSV prediction

💠 Adjustable decision threshold (business control)

💠 Fraud probability visualization

💠 Downloadable prediction results

This project simulates a real-world banking fraud detection system where the cost of false negatives and false positives must be balanced.

# DEMO FEATURES

• Predict fraud for a single transaction

• Upload CSV file for batch predictions

• Threshold slider to control sensitivity

• Shows fraud probability

• Download prediction results as CSV

• Clean & interactive UI using Streamlit

# Machine Learning Models Used

1.Logistic Regression (baseline)

2.Random Forest Classifier (final model)

Final Model Performance (on test set)
Model	            ROC AUC	FraudRecall	  Fraud Precision	Fraud F1
Logistic Regression	 ~0.97	~0.91	        Very Low	      Low
Random Forest	     ~0.978	~0.83	         ~0.82      	~0.82

➡️ Random Forest selected as final model due to much better balance between precision and recall.

# Project Structure
```
credit_card_fraud_detection_system/
│
├── app.py # Streamlit web application
├── requirements.txt                  # Project dependencies
├── README.md # Project documentation
│
├── data/
│ └── creditcard.csv                  # Original dataset (not tracked if too large)
│
├── notebooks/
│ ├── 01_eda.ipynb                    # Exploratory Data Analysis
│ ├── 02_preprocessing.ipynb          # Data cleaning & feature engineering
│ └── 03_training.ipynb               # Model training & evaluation
│
├── model/
│ ├── final_model.pkl                 # Final Random Forest model (used in app)
│ └── fraud_lr.pkl                    # Logistic Regression baseline model
│
└── assets/
  ├── home_page.png
  ├── batch_transaction_prediction.png
  └── single_transaction_prediction.png                  # App screenshots
```
## 📸 App Screenshots

### 🔹 Main Interface
![Main App](assets/home_page.png)

### 🔹 Single Transaction Prediction
![Single Prediction](assets/single_transaction_prediction.png)

### 🔹 Batch Prediction
![Batch Prediction](assets/batch_transaction_prediction.png)

# How to Run Locally
1️⃣ Clone the repository
git clone https://github.com/Tushar-Sekhri/insurance_lead_scoring.git
cd credit_card_fraud_detection_system


2️⃣ Create virtual environment
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows

3️⃣ Install dependencies
pip install -r requirements.txt


Or manually:

pip install 1.streamlit 2.scikit-learn 3.pandas 4.numpy 5.joblib

4️⃣ Run the app
streamlit run app.py

📄 CSV Input Format.

Must contain exactly 30 columns

Must NOT include Class column

Column order must match training data:

Time, V1, V2, ..., V28, Amount

**Threshold Tuning**

Slider controls when a transaction is flagged as fraud

Lower threshold → catches more frauds, more false alarms

Higher threshold → fewer false alarms, more frauds missed

This simulates real banking business decisions.

**Business Use Case**

Banks lose:

Money if fraud is missed (False Negative)

Customers if legit transactions are blocked (False Positive)

This system lets the bank control this tradeoff dynamically.

Dataset:

Source: Kaggle Credit Card Fraud Dataset

Highly imbalanced dataset (~0.17% fraud)


**Why This Project Is Special**

Not just a model — it's a decision system Has:

💠 Model comparison

💠 Threshold tuning

💠 UI deployment

💠 Batch + single prediction

💠 Very close to real industry ML workflow

**Future Improvements**

Add explainability (SHAP)

Add transaction risk categories

Add database logging

Deploy online (Streamlit Cloud)

# Author

Tushar Sekhri
B.Tech CSE (6th Sem)
