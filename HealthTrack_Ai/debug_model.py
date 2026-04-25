import pickle
import numpy as np

# Load the model
with open('models/disease_prediction_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load symptom names
with open('models/symptom_names.pkl', 'rb') as f:
    symptom_names = pickle.load(f)

# Create a dummy input (all zeros)
dummy_input = np.zeros((1, len(symptom_names)))

# Predict
pred = model.predict(dummy_input)
print(f"Prediction for zero vector: {pred}")

# Try a random input
random_input = np.random.rand(1, len(symptom_names))
pred2 = model.predict(random_input)
print(f"Prediction for random input: {pred2}")

# Check if model always predicts the same class
print(f"Model classes: {model.classes_}")