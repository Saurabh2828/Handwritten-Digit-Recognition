from flask import Flask, render_template, request, jsonify
import numpy as np
import tensorflow as tf
import base64, re, io
from PIL import Image

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("mnist_cnn.h5")

def preprocess_image(image_data):
    # Remove base64 header if present
    image_data = re.sub('^data:image/.+;base64,', '', image_data)

    # Decode image
    image = Image.open(io.BytesIO(base64.b64decode(image_data))).convert('L')

    # Resize to 28x28 (MNIST format)
    image = image.resize((28, 28), Image.LANCZOS)

    # Convert to numpy array
    image = np.array(image)

    # Invert colors (MNIST digits are white on black)
    image = 255 - image

    # Normalize
    image = image / 255.0

    # Reshape for CNN
    image = image.reshape(1, 28, 28, 1).astype("float32")

    return image

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        img_data = data['image']
        processed_img = preprocess_image(img_data)

        # Predict digit
        prediction = model.predict(processed_img)
        digit = int(np.argmax(prediction))
        confidence = float(np.max(prediction))

        return jsonify({'prediction': digit, 'confidence': confidence})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == "__main__":
    app.run(debug=True)
