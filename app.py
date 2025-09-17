from flask import Flask, render_template, request, redirect, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Load the trained model
model = load_model('myopia_cnn_model.h5')

# Define class labels (adjust according to your model)
class_labels = {0: 'No Myopia', 1: 'Myopia'}

def predict_myopia(img_path):
    # Load and preprocess image
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    # Model prediction (sigmoid)
    prob = model.predict(img_array)[0][0]  # probability of class 0 (Myopia)

    # Determine class
    if prob >= 0.5:
        predicted_class = 0  # Myopia
        confidence = prob
    else:
        predicted_class = 1  # No Myopia
        confidence = 1 - prob

    return class_labels[predicted_class], float(confidence)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'image' not in request.files or request.files['image'].filename == '':
            return redirect(request.url)

        file = request.files['image']
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        prediction, confidence = predict_myopia(file_path)
        confidence_percent = round(confidence * 100, 2)
        image_url = url_for('static', filename='uploads/' + filename)

        return render_template('index.html', prediction=prediction, confidence=confidence_percent, image_url=image_url)

    return render_template('index.html')


if __name__ == '__main__':
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
