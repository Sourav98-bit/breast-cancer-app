from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np
import os

# Initialize the Flask app
app = Flask(__name__)

# --- Load the Model ---
# Load the trained pipeline (which includes the scaler and the model)
model_filename = 'model.pkl'

if not os.path.exists(model_filename):
    print(f"Error: Model file '{model_filename}' not found.")
    print("Please run 'python train.py' first to create the model.")
    # We're not exiting here, as Flask will run, but /predict will fail.
    # This allows the user to see the page, but an error will be logged.
    model = None
else:
    try:
        model = joblib.load(model_filename)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None

# Define the top 5 features (must be in the same order as training)
TOP_5_FEATURES = [
    'concave points_worst',
    'perimeter_worst',
    'radius_worst',
    'concave points_mean',
    'area_worst'
]

# --- Define Routes ---

@app.route('/', methods=['GET'])
def home():
    """Render the main HTML page."""
    # Render the form. No prediction yet.
    return render_template('index.html', prediction_text='', probability_text='')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle the POST request from the form and return a prediction."""
    
    if model is None:
        return render_template('index.html', 
                               prediction_text='Error: Model is not loaded. Please check server logs.',
                               probability_text='')

    try:
        # Get the form data
        # We use request.form.get(name, type=float) for validation
        features = [
            request.form.get('concave_points_worst', type=float),
            request.form.get('perimeter_worst', type=float),
            request.form.get('radius_worst', type=float),
            request.form.get('concave_points_mean', type=float),
            request.form.get('area_worst', type=float)
        ]

        # Check if any feature is None (which happens if it's empty or invalid)
        if any(f is None for f in features):
            raise ValueError("Invalid input. Please ensure all fields are filled with numbers.")

        # Convert to a 2D numpy array, as the model expects a batch
        # The order must match TOP_5_FEATURES
        final_features = [np.array(features)]

        # Make prediction
        prediction = model.predict(final_features)
        
        # Get prediction probabilities
        probabilities = model.predict_proba(final_features)

        # Format the output
        if prediction[0] == 1:
            output = "Malignant"
            # Get the probability of class 1 (Malignant)
            prob_text = f"Probability of Malignancy: {probabilities[0][1] * 100:.2f}%"
        else:
            output = "Benign"
            # Get the probability of class 0 (Benign)
            prob_text = f"Probability of Benign: {probabilities[0][0] * 100:.2f}%"

        # Render the page again, this time with the prediction
        return render_template('index.html', prediction_text=output, probability_text=prob_text)

    except ValueError as ve:
        # Handle bad input from the user
        return render_template('index.html', prediction_text=str(ve), probability_text='')
    except Exception as e:
        # Handle any other errors
        print(f"Prediction Error: {e}")
        return render_template('index.html', 
                               prediction_text='Error during prediction. Please try again.',
                               probability_text='')

# This allows running the app with 'python app.py'
if __name__ == "__main__":
    # Set debug=True for development. It will auto-reload the server on code changes.
    # Turn this to False for production.
    app.run(debug=True)