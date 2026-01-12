import streamlit as st
import pandas as pd
import numpy as np
import joblib
model = joblib.load("model/final_model.pkl")
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")

st.title("Credit Card Fraud Detection")
st.write("This app uses a trained Machine Learning model to detect fraudulent transactions.")

# ----------------------------Threshold slider----------------------------
st.markdown("## Set Classification Threshold")
threshold = st.slider("if predicted probability >= threshold, classify as Fraud", 
                      min_value=0.01, max_value=0.99, value=0.55, step=0.01)
st.write(f"Current Threshold: {threshold}")


#----------------------------Tabs----------------------------
tab1, tab2 = st.tabs(["Single Transaction Prediction", "Batch Transaction Prediction"]) 
#----------------------------Tab 1----------------------------
with tab1:
    st.subheader("Single Transaction Prediction")
    st.markdown("Input the transaction details below to predict if it's fraudulent.")
    st.write("### Paste one transaction row (comma separated, WITHOUT Class column)")

    example_row = "0,-1.359807,-0.072781,2.536347,1.378155,-0.338321,0.462388,0.239599,0.098698,0.363787,0.090794,-0.551600,-0.617801,-0.991390,-0.311169,1.468177,-0.470401,0.207971,0.025791,0.403993,0.251412,-0.018307,0.277838,-0.110474,0.066928,0.128539,-0.189115,0.133558,-0.021053,149.62"
    user_input = st.text_area(
        "Transaction Row",
        value= example_row,
        height=120)
if st.button("Predict Single Transaction"):
        try:
            input_data = [float(x) for x in user_input.split(",")]
            if len(input_data) != 30:
                st.error(f"Please enter exactly 30 values. but got {len(input_data)}")
            else:
                input_array = np.array(input_data).reshape(1, -1)
                prob = model.predict_proba(input_array)[0][1]
                st.write(f"### 📊 Fraud Probability: **{prob:.4f}**")
                if prob >= threshold:
                    st.error("### ❗ Prediction: FRAUD TRANSACTION")
                else:
                    st.success("### ✅ Prediction: LEGIT TRANSACTION")
                
        except ValueError:
            st.error("Invalid input. Please ensure all values are numeric and comma separated.")
        except Exception as e:
            st.error(f"Error processing file: {e}")

#----------------------------Tab 2----------------------------
with tab2:
    st.subheader("Batch Transaction Prediction")
    st.markdown("Upload a CSV file containing multiple transactions to predict fraud.")
    st.write("### Upload CSV file (WITHOUT Class column)")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)
        
            if data.shape[1] != 30:
                st.error(f"Please upload a CSV with exactly 30 columns. but got {data.shape[1]} columns")
            else:
                st.write("### Uploaded Data Preview:")
                st.dataframe(data.head())

                if st.button("Predict Batch Transactions"):
                    probs = model.predict_proba(data)[:, 1]
                    predictions = ["FRAUD" if p >= threshold else "LEGIT" for p in probs]
                    results_df = data.copy()
                    results_df["Fraud_Probability"] = probs
                    results_df["Prediction"] = predictions

                    st.write("### Prediction Results:")
                    st.dataframe(results_df)

                    csv = results_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Predictions as CSV",
                        data=csv,
                        file_name='fraud_predictions.csv',
                        mime='text/csv',
                    )
        except Exception as e:
            st.error(f"Error processing file: {e}")
st.markdown("---")
st.markdown("Developed by Tushar Sekhri")
