import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from flask import Flask, request, render_template
import os

# --- Part 1: Model Training (Run this part once) ---
def train_and_save_model():
    """Loads data, trains the model, and saves it to a file."""
    try:
        # Load data
        data = pd.read_csv('students.csv')

        # Features and target
        X = data[['study_hours', 'attendance', 'past_performance']]
        y = data['grade']

        # Split data for evaluation
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train model
        model = LinearRegression()
        model.fit(X_train, y_train)

        # Evaluate
        score = model.score(X_test, y_test)
        print(f"Model training complete. R^2 score: {score:.2f}")

        # Save the trained model to a file
        joblib.dump(model, 'model.pkl')
        print("Model saved to model.pkl")

    except FileNotFoundError:
        print("Error: 'students.csv' not found. Please create it and run the training again.")
    except Exception as e:
        print(f"An error occurred during training: {e}")

# --- Part 2: Web Application (Loads the pre-trained model) ---
app = Flask(__name__)

# Load the pre-trained model
try:
    model = joblib.load('model.pkl')
    print("Model loaded successfully.")
except FileNotFoundError:
    print("Error: 'model.pkl' not found. Please run the training part of the script first.")
    model = None # Set model to None if it can't be loaded

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('index.html', prediction_text='Error: Model is not loaded. Please check server logs.')

    try:
        # Get form data and convert to float
        study_hours = float(request.form['study_hours'])
        attendance = float(request.form['attendance'])
        past_performance = float(request.form['past_performance'])

        # Create a DataFrame for the model
        input_data = pd.DataFrame([[study_hours, attendance, past_performance]],
                                  columns=['study_hours', 'attendance', 'past_performance'])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        return render_template('index.html', prediction_text=f'Predicted Grade: {prediction:.2f}')
    
    except ValueError:
        return render_template('index.html', prediction_text='Error: Please enter valid numbers for all fields.')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {e}')

if __name__ == "__main__":
    # To train the model, uncomment the line below and run the script once
    # train_and_save_model()
    
    # To run the web app, keep the line below uncommented
    app.run(debug=True)