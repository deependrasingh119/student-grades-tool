import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv('students.csv')

# Features and target
X = data[['study_hours', 'attendance', 'past_performance']]
y = data['grade']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
score = model.score(X_test, y_test)
print(f"Model R^2 score: {score:.2f}")
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        study_hours = float(request.form['study_hours'])
        attendance = float(request.form['attendance'])
        past_performance = float(request.form['past_performance'])

        input_data = pd.DataFrame([[study_hours, attendance, past_performance]],
                                  columns=['study_hours', 'attendance', 'past_performance'])
        prediction = model.predict(input_data)[0]
        return render_template('index.html', prediction_text=f'Predicted Grade: {prediction:.2f}')
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {e}')

if __name__ == "__main__":
    app.run(debug=True)
