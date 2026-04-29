from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("models/random_forest_model.pkl")
print(model.feature_names_in_)

@app.route("/")
def home():
    return "API running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    try:
        # Create dataframe with correct order
        input_df = pd.DataFrame([{
            "Pclass": data["Pclass"],
            "Sex": data["Sex"],
            "Age": data["Age"],
            "SibSp": data["SibSp"],
            "Parch": data["Parch"],
            "Fare": data["Fare"],
            "Embarked": data["Embarked"],
            "FamilySize": data["SibSp"] + data["Parch"] + 1,
            "IsAlone": 1 if (data["SibSp"] + data["Parch"]) == 0 else 0,
            "Title": data["Title"]
        }])

        prediction = model.predict(input_df)

        return jsonify({
            "survived": int(prediction[0])
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        })
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)