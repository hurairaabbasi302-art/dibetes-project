import pandas as pd
df=pd.read_csv("/content/diabetes.csv")
X=df.drop('Outcome',axis=1)
y=df['Outcome']
print(X)
print(y)
print("------------------------------------------------------------")



from sklearn.preprocessing import LabelEncoder
import pandas as pd
enc = LabelEncoder()
for col in X.columns:
    if X[col].dtype == 'object':
     X[col]=enc.fit_transform(X[col].astype('str'))
print(X)
print("-----------------------------------------------------------")


from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)
print(X)

print("-------------------------------------------------------------")

from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
X = sc.fit_transform(X)
print(X)

print("-------------------------------------------------------------")

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train)
print(X_test)
print(y_train)
print(y_test)
print("--------------------------------------------------------------")

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)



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
