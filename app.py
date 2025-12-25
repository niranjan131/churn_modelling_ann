
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model  
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
import pickle


model = load_model('ann_model.h5')
with open('label_encoder_gender.pkl', 'rb') as f:
    label_encoder   = pickle.load(f)
with open('onehot_encoder_geography.pkl', 'rb') as f:
    ohe = pickle.load(f)        
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
st.title("Customer Churn Prediction")

st.sidebar.header("Input Customer Data")    
CreditScore = st.sidebar.slider('Credit Score', 350, 850, 600)
Geography = st.sidebar.selectbox('Geography', ohe.categories_[0])
Gender = st.sidebar.selectbox('Gender', label_encoder.classes_)
Age = st.sidebar.slider('Age', 18, 92, 30)
Tenure = st.sidebar.slider('Tenure', 0, 10, 5)
Balance = st.sidebar.slider('Balance', 0.0, 250000.0, 10000.0)
NumOfProducts = st.sidebar.slider('Number of Products', 1, 4, 1)
HasCrCard = st.sidebar.selectbox('Has Credit Card', (0, 1))
IsActiveMember = st.sidebar.selectbox('Is Active Member', (0, 1))
EstimatedSalary = st.sidebar.slider('Estimated Salary', 1000.0, 200000.0, 50000.0)
# data = {'CreditScore': CreditScore,
#         'Geography': Geography,
#         'Gender': Gender,
#         'Age': Age,
#         'Tenure': Tenure,
#         'Balance': Balance, 
#         'NumOfProducts': NumOfProducts,
#         'HasCrCard': HasCrCard,
#         'IsActiveMember': IsActiveMember,
#         'EstimatedSalary': EstimatedSalary}
features = pd.DataFrame({
    'CreditScore': [CreditScore],
    'Gender': [label_encoder.transform([Gender])[0]],
    'Age': [Age],
    'Tenure': [Tenure],
    'Balance': [Balance],
    'NumOfProducts': [NumOfProducts],
    'HasCrCard': [HasCrCard],
    'IsActiveMember': [IsActiveMember],
    'EstimatedSalary': [EstimatedSalary]
})

# One hot encode 'Geography'
geo_encoded = ohe.transform([[Geography]]).toarray()
geo_df = pd.DataFrame(geo_encoded, columns=ohe.get_feature_names_out(['Geography']))
# Combine with original dataframe
input_df = pd.concat([features.reset_index(drop=True), geo_df], axis=1)   
# Label encode 'Gender'
# input_df['Gender'] = label_encoder.transform(input_df['Gender'])
# Scale the input features  
input_df = scaler.transform(input_df)
st.subheader('Customer Input Data')
st.write(features)     

# Predict churn
prediction = model.predict(input_df)
prediction_proba = prediction[0][0]
st.subheader('Churn Prediction')
st.write(f"Churn Probability: {prediction_proba:.4f}")
if prediction_proba > 0.5:
    st.write("The customer is likely to churn.")    
else:
    st.write("The customer is unlikely to churn.")