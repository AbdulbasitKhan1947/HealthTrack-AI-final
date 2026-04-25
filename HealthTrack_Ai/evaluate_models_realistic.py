# evaluate_models_realistic.py
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
from prediction_routes import PredictionRoutes
from database import Database

# Load ML model
model_path = 'models/disease_prediction_model.pkl'
symptom_path = 'models/symptom_names.pkl'
encoder_path = 'models/disease_label_encoder.pkl'

with open(model_path, 'rb') as f:
    ml_model = pickle.load(f)

with open(symptom_path, 'rb') as f:
    symptom_names = pickle.load(f)

with open(encoder_path, 'rb') as f:
    label_encoder = pickle.load(f)

# Initialize rule-based system
db = Database()
rule_model = PredictionRoutes(db)

# ============================================
# Manual test set: 30 cases
# Format: (symptoms_list, expected_disease_name)
# The expected disease name must exactly match a disease in your rule-based map.
# ============================================
test_cases = [
    # Respiratory / Infectious
    (['fever', 'cough', 'fatigue', 'body aches', 'chills'], 'Influenza (Flu)'),
    (['sore throat', 'cough', 'runny nose', 'nasal congestion', 'fever'], 'Common Cold'),
    (['cough', 'shortness of breath', 'wheezing', 'chest tightness'], 'Asthma'),
    (['fever', 'cough', 'shortness of breath', 'difficulty breathing', 'loss of smell'], 'COVID-19'),
    (['sore throat', 'fever', 'swollen lymph nodes', 'fatigue'], 'Strep Throat'),
    (['fever', 'cough', 'sputum production', 'chest pain', 'difficulty breathing'], 'Pneumonia'),
    (['nasal congestion', 'facial pain', 'facial pressure', 'headache', 'nasal discharge'], 'Sinusitis'),
    (['cough', 'wheezing', 'shortness of breath', 'chest tightness'], 'Bronchitis'),
    (['fever', 'rash', 'joint pain', 'headache', 'body aches'], 'Dengue Fever'),
    (['ear pain', 'ear discharge', 'hearing loss', 'fever'], 'Ear Infection'),
    # Neurological
    (['headache', 'nausea', 'dizziness', 'sensitivity to light', 'vision problems'], 'Migraine'),
    (['headache', 'confusion', 'fever', 'stiffness', 'sensitivity to light'], 'Meningitis'),
    (['weakness', 'numbness', 'facial weakness', 'vision problems', 'confusion'], 'Stroke'),
    (['tremors', 'stiffness', 'slowness of movement', 'balance issues'], "Parkinson's Disease"),
    (['memory problems', 'confusion', 'difficulty speaking', 'personality changes'], "Alzheimer's Disease"),
    (['seizures', 'confusion', 'loss of consciousness', 'muscle twitching'], 'Epilepsy'),
    # Gastrointestinal
    (['nausea', 'vomiting', 'diarrhea', 'abdominal pain', 'fever'], 'Gastroenteritis'),
    (['heartburn', 'regurgitation', 'chest pain', 'difficulty swallowing'], 'GERD'),
    (['abdominal pain', 'bloating', 'constipation', 'diarrhea', 'cramping'], 'IBS'),
    (['jaundice', 'abdominal pain', 'fatigue', 'dark urine', 'loss of appetite'], 'Hepatitis'),
    (['constipation', 'bloating', 'abdominal pain', 'straining'], 'Constipation'),
    # Cardiovascular
    (['chest pain', 'shortness of breath', 'arm pain', 'jaw pain', 'sweating'], 'Heart Attack'),
    (['palpitations', 'irregular heartbeat', 'dizziness', 'chest pain'], 'Arrhythmia'),
    (['high blood pressure', 'headache', 'dizziness', 'vision problems'], 'Hypertension'),
    # Musculoskeletal
    (['joint pain', 'stiffness in joints', 'swelling in joints', 'fatigue'], 'Rheumatoid Arthritis'),
    (['back pain', 'leg pain', 'numbness', 'tingling'], 'Sciatica'),
    (['joint pain', 'stiffness', 'swelling', 'age over 50'], 'Osteoarthritis'),
    # Dermatological
    (['rash', 'itching', 'dry skin', 'redness', 'scaling'], 'Eczema'),
    (['rash', 'itching', 'redness', 'dry patches', 'scaling'], 'Psoriasis'),
    (['hair loss', 'scalp itching', 'scaling', 'bald patches'], 'Alopecia'),
]

print(f"Loaded {len(test_cases)} test cases.\n")

# ============================================
# Helper: convert symptom list to feature vector for ML
# ============================================
def symptoms_to_vector(symptoms):
    vec = np.zeros(len(symptom_names))
    for sym in symptoms:
        if sym in symptom_names:
            idx = symptom_names.index(sym)
            vec[idx] = 1
    return vec.reshape(1, -1)

# ============================================
# Evaluate both models
# ============================================
ml_predictions = []
rule_predictions = []
expected = []

for i, (symptoms, expected_disease) in enumerate(test_cases):
    expected.append(expected_disease)
    
    # ML prediction
    vec = symptoms_to_vector(symptoms)
    pred_idx = ml_model.predict(vec)[0]
    ml_pred = label_encoder.inverse_transform([pred_idx])[0]
    ml_predictions.append(ml_pred)
    
    # Rule-based prediction
    rule_result = rule_model.predict(symptoms)
    rule_pred = rule_result['disease']
    rule_predictions.append(rule_pred)
    
    print(f"Case {i+1}: Symptoms={symptoms[:3]}... Expected={expected_disease}, ML={ml_pred}, Rule={rule_pred}")

# ============================================
# Calculate accuracies
# ============================================
ml_acc = accuracy_score(expected, ml_predictions)
rule_acc = accuracy_score(expected, rule_predictions)

print("\n" + "="*50)
print("RESULTS")
print("="*50)
print(f"Logistic Regression Accuracy: {ml_acc:.2%} ({sum(1 for e,p in zip(expected, ml_predictions) if e==p)}/{len(test_cases)})")
print(f"Rule-Based Accuracy:          {rule_acc:.2%} ({sum(1 for e,p in zip(expected, rule_predictions) if e==p)}/{len(test_cases)})")

# ============================================
# Save detailed results to CSV
# ============================================
df = pd.DataFrame({
    'Symptoms': [', '.join(s) for s, _ in test_cases],
    'Expected': expected,
    'ML_Prediction': ml_predictions,
    'Rule_Prediction': rule_predictions,
    'ML_Correct': [1 if e==p else 0 for e,p in zip(expected, ml_predictions)],
    'Rule_Correct': [1 if e==p else 0 for e,p in zip(expected, rule_predictions)]
})
df.to_csv('model_comparison_results.csv', index=False)
print("\nDetailed results saved to model_comparison_results.csv")

# ============================================
# Accuracy comparison bar chart
# ============================================
models = ['Logistic Regression', 'Rule-Based']
accuracies = [ml_acc, rule_acc]

plt.figure(figsize=(6, 5))
bars = plt.bar(models, accuracies, color=['#e74c3c', '#2ecc71'])
plt.ylim(0, 1)
plt.ylabel('Accuracy')
plt.title('Model Accuracy on Manual Test Set (30 cases)')
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{acc:.2%}', ha='center', fontweight='bold')
plt.savefig('realistic_accuracy_comparison.png', dpi=150)
plt.close()
print("Saved realistic_accuracy_comparison.png")

# ============================================
# Confusion matrix for rule-based (optional)
# ============================================
# Create a mapping of unique diseases in test set
unique_diseases = sorted(set(expected))
label_to_idx = {d: i for i, d in enumerate(unique_diseases)}
y_true_idx = [label_to_idx[e] for e in expected]
y_pred_idx = [label_to_idx[p] for p in rule_predictions]
cm = confusion_matrix(y_true_idx, y_pred_idx)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=unique_diseases, yticklabels=unique_diseases)
plt.title('Confusion Matrix - Rule-Based System')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('rule_confusion_matrix.png', dpi=150)
plt.close()
print("Saved rule_confusion_matrix.png")

print("\n✅ Evaluation complete. Check the generated PNG files and CSV.")