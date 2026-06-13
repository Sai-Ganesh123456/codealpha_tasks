from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    income = float(request.form["income"])
    salary = float(request.form["salary"])
    bank_accounts = float(request.form["bank_accounts"])
    credit_cards = float(request.form["credit_cards"])
    interest_rate = float(request.form["interest_rate"])
    loans = float(request.form["loans"])

    features = np.array([
        [
            age,
            income,
            salary,
            bank_accounts,
            credit_cards,
            interest_rate,
            loans
        ]
    ])

    features = scaler.transform(features)

    prediction = model.predict(features)

    score = encoder.inverse_transform(prediction)[0]

    return render_template(
        "index.html",
        prediction_text=f"Credit Score: {score}"
    )

if __name__ == "__main__":
    app.run(debug=True)