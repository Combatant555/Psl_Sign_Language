from flask import Flask, render_template, jsonify, request
import numpy as np
import tensorflow as tf
import pyttsx3

app = Flask(__name__)
model = tf.keras.models.load_model("model/ann_model.h5")
engine = pyttsx3.init()
labels = ["Hello", "Thanks", "Yes", "No"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = np.array(request.json["features"]).reshape(1, -1)
    prediction = model.predict(data)
    result = labels[np.argmax(prediction)]
    engine.say(result)
    engine.runAndWait()
    return jsonify({"text": result})

if __name__ == "__main__":
    app.run()
