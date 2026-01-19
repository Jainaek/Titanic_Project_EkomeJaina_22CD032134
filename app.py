from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

with open("model/titanic_survival_model.pkl", "rb") as f:
    model, scaler = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        pclass = int(request.form["Pclass"])
        sex = int(request.form["Sex"])
        age = float(request.form["Age"])
        fare = float(request.form["Fare"])
        embarked = int(request.form["Embarked"])

        features = np.array([[pclass, sex, age, fare, embarked]])
        scaled_features = scaler.transform(features)
        prediction = model.predict(scaled_features)[0]

        result = "Survived" if prediction == 1 else "Did Not Survive"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
