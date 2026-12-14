


import pickle
from sklearn.pipeline import Pipeline

# imputer, scaler aur KNN model ko ek saath jor dein
full_model = Pipeline([
    ('imputer', imputer),
    ('scaler', sc),
    ('knn', model)
])

# pkl file save karein
with open('KNNmodel.pkl', 'wb') as f:
    pickle.dump(full_model, f)

print("KNNmodel.pkl ban gayi!")

# Google Colab se computer mein download karein
from google.colab import files
files.download('KNNmodel.pkl')


import pickle

import pandas as pd
import streamlit as st

# model load karein
with open("KNNmodel.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Diabetes Prediction")

# har column ke liye ek input box
data = {}
for col in model.feature_names_in_:
    data[col] = st.number_input(col, min_value=0.0)

if st.button("Predict"):
    result = model.predict(pd.DataFrame([data]))[0]

    if result == 1:
        st.error("Diabetes hone ka imkaan hai")
    else:
        st.success("Diabetes hone ka imkaan nahi hai")
