import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

data=pd.read_csv("diabetes.csv")

cols=["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]
for col in cols:
    data[col]=data[col].replace(0,np.nan)
    data[col]=data[col].fillna(data[col].mean())

x=data.drop("Outcome",axis=1)
y=data["Outcome"]

x_train, x_test, y_train, y_test=train_test_split(x, y, test_size=0.2, random_state=42)
model=LogisticRegression(max_iter=1000)


model.fit(x_train, y_train)
y_pred=model.predict(x_test)


print("accuracy score is:",accuracy_score(y_test,y_pred))

with open("diabetes_model.pkl","wb") as file:
    pickle.dump(model,file)
