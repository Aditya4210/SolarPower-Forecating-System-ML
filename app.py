from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        hour = int(request.form['hour'])
        day = int(request.form['day'])
        month = int(request.form['month'])

        # same feature logic
        is_day = 1 if 6 <= hour <= 18 else 0

        features = np.array([[hour, day, month, is_day]])

        prediction = model.predict(features)[0]

        return render_template(
            "index.html",
            prediction_text=f"Predicted AC Power: {round(prediction, 2)}"
        )
    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)