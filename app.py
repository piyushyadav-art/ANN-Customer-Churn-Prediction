import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle

# Loading the training model
# model = tf.keras.models.load_model('churn_model.h5')
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('churn_model.h5')

model = load_model()

# Load the encoders and scaler
with open('label_encoder.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)
with open('onehot_encoder.pkl', 'rb') as file:
    onehot_encoder_geography = pickle.load(file)
with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

## Streamlit app
st.title("Customer Churn Prediction")

# User input for prediction
geography = st.selectbox('Geography',onehot_encoder_geography.categories_[0])
gender = st.selectbox('Gender',label_encoder_gender.classes_)
age = st.slider('Age', 18, 100, 30)
balance = st.number_input('Balance', min_value=0.0, step=100.0)
credit_score = st.slider('Credit_Score', 300, 850, 600)
estimated_salary = st.number_input('Estimated_Salary', min_value=0.0, step=100.0)
tenure = st.slider('Tenure', 0, 10, 1)
num_of_producta = st.slider('Num_of_Products', 1, 4,2)
has_cr_card = st.selectbox('Has Credit Card', [0,1])
is_active_member = st.selectbox('Is Active Member',[0,1])

# Prepairing the input data for prediction
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender':[label_encoder_gender.transform([gender])[0]],
    'Age':[age],
    'Tenure':[tenure],
    'Balance':[balance],
    'NumOfProducts':[num_of_producta],
    'HasCrCard':[has_cr_card],
    'IsActiveMember':[is_active_member],
    'EstimatedSalary':[estimated_salary]
})

# One Hot encoded 'Geography'
geo_input = pd.DataFrame({
    'Geography': [geography]
})

geo_encoded = onehot_encoder_geography.transform(geo_input).toarray()
geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geography.get_feature_names_out(['Geography']))

# Combine one-hot encoded columns with input data
input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

# Scale the input data
input_data_scaled = scaler.transform(input_data)

# Prediction churn
# prediction = model.predict(input_data_scaled)
prediction = model.predict(input_data_scaled, verbose=0)
prediction_proba = prediction[0][0]

if prediction_proba > 0.5:
    st.write('The customer is likely to churn.')
else:
    st.write('The customer is not likely to churn.')

if st.button("Predict Churn"):

    prediction = model.predict(input_data_scaled, verbose=0)
    prediction_proba = prediction[0][0]

    st.write(f"Churn Probability: {prediction_proba:.2%}")

    if prediction_proba > 0.5:
        st.error("Customer is likely to churn.")
    else:
        st.success("Customer is not likely to churn.")