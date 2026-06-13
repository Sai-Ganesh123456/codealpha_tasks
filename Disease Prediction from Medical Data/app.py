import pickle
import numpy as np
from flask import Flask, render_template, request

app=Flask(__name__)
model=pickle.load(open("diabetes_model.pkl","rb"))
@app.route("/",methods=["GET", "POST"])
def home():
    prediction=None
    if request.method=="POST":
        pregnancies = float(request.form["pregnancies"])
        glucose = float(request.form["glucose"])
        bp = float(request.form["bp"])
        skin = float(request.form["skin"])
        insulin = float(request.form["insulin"])
        bmi = float(request.form["bmi"]) 
        dpf = float(request.form["dpf"])
        age = float(request.form["age"])

        features = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
        result = model.predict(features)

        prediction = "Diabetic" if result[0] == 1 else "Not Diabetic"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)