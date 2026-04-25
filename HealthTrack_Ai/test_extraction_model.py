# test_extraction_model.py
import requests
import time
import json
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

# ============================================
# Test cases: (description, expected symptoms list)
# ============================================
test_cases = [
    ("I have fever, cough, and fatigue.", ["fever", "cough", "fatigue"]),
    ("I'm feeling cold, shivering, and my whole body aches.", ["chills", "body aches"]),
    ("I have a headache and my stomach hurts.", ["headache", "abdominal pain"]),
    ("I feel nauseous and I've been vomiting.", ["nausea", "vomiting"]),
    ("I have chest pain and shortness of breath.", ["chest pain", "shortness of breath"]),
    ("I'm very tired, have no appetite, and my joints hurt.", ["fatigue", "loss of appetite", "joint pain"]),
    ("I have a rash on my arms that itches.", ["rash", "itching"]),
    ("I can't sleep and I feel anxious.", ["insomnia", "anxiety"]),
    ("I have frequent urination and increased thirst.", ["frequent urination", "increased thirst"]),
    ("I have back pain and numbness in my leg.", ["back pain", "numbness"]),
]

# ============================================
# Function to call the extraction endpoint
# ============================================
def extract_symptoms(description, base_url="http://localhost:5000"):
    """Call the /extract-symptoms endpoint and return extracted symptom keys."""
    try:
        # You need to be logged in; we'll simulate a session. For simplicity,
        # we'll assume the endpoint is accessible without authentication for testing.
        # If authentication is required, you can add a test user cookie.
        # Alternatively, we'll call Ollama directly (see option below).
        response = requests.post(
            f"{base_url}/extract-symptoms",
            json={"description": description},
            headers={"Content-Type": "application/json"}
        )
        if response.status_code == 200:
            data = response.json()
            return [s['key'] for s in data.get('symptoms', [])]
        else:
            print(f"Error {response.status_code}: {response.text}")
            return []
    except Exception as e:
        print(f"Request failed: {e}")
        return []

# ============================================
# Alternative: direct Ollama call (if you don't want to run Flask)
# ============================================
def extract_symptoms_direct(description):
    """Call Ollama directly (requires ollama installed and model pulled)."""
    import ollama
    import json
    import re
    model_name = 'tinyllama'
    prompt = f"Extract symptoms from this text. Return ONLY a JSON list of symptom names, like [\"fever\",\"cough\"]. Text: {description}"
    try:
        response = ollama.chat(model=model_name, messages=[
            {'role': 'system', 'content': 'You are a symptom extractor. Output only a JSON list.'},
            {'role': 'user', 'content': prompt}
        ])
        llm_output = response['message']['content'].strip()
        start = llm_output.find('[')
        end = llm_output.rfind(']') + 1
        if start != -1 and end > 0:
            json_str = llm_output[start:end]
            extracted = json.loads(json_str)
            if isinstance(extracted, list):
                return [s.lower() for s in extracted]
    except:
        pass
    return []

# ============================================
# Evaluate the extraction
# ============================================
# Choose method: 'flask' or 'direct'
METHOD = 'direct'  # change to 'flask' if you want to test via running server

extract_func = extract_symptoms_direct if METHOD == 'direct' else extract_symptoms

results = []
times = []

print("Testing symptom extraction...\n")
for desc, expected in test_cases:
    start = time.time()
    extracted = extract_func(desc)
    elapsed = time.time() - start
    times.append(elapsed)
    # Convert expected and extracted to sets for comparison
    expected_set = set(expected)
    extracted_set = set(extracted)
    tp = len(expected_set & extracted_set)
    fp = len(extracted_set - expected_set)
    fn = len(expected_set - extracted_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    results.append({
        'description': desc,
        'expected': expected,
        'extracted': extracted,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'time': elapsed
    })
    print(f"Desc: {desc[:50]}...")
    print(f"  Expected: {expected}")
    print(f"  Extracted: {extracted}")
    print(f"  Precision: {precision:.2f}, Recall: {recall:.2f}, F1: {f1:.2f}, Time: {elapsed:.2f}s\n")

# Overall metrics
avg_precision = np.mean([r['precision'] for r in results])
avg_recall = np.mean([r['recall'] for r in results])
avg_f1 = np.mean([r['f1'] for r in results])
avg_time = np.mean(times)

print("==========================================")
print(f"Overall Average Precision: {avg_precision:.2%}")
print(f"Overall Average Recall:    {avg_recall:.2%}")
print(f"Overall Average F1-score:  {avg_f1:.2%}")
print(f"Average Extraction Time:   {avg_time:.2f} seconds")
print("==========================================")

# ============================================
# Generate graphs
# ============================================
# 1. Bar chart: Precision, Recall, F1 per test case
cases = [f"Case {i+1}" for i in range(len(test_cases))]
x = np.arange(len(cases))
width = 0.25

plt.figure(figsize=(12, 6))
plt.bar(x - width, [r['precision'] for r in results], width, label='Precision', color='#2ecc71')
plt.bar(x, [r['recall'] for r in results], width, label='Recall', color='#3498db')
plt.bar(x + width, [r['f1'] for r in results], width, label='F1-score', color='#e74c3c')
plt.xlabel('Test Case')
plt.ylabel('Score')
plt.title('Symptom Extraction Performance per Case')
plt.xticks(x, cases, rotation=45)
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig('extraction_performance.png', dpi=150)
plt.close()
print("Saved extraction_performance.png")

# 2. Bar chart: Extraction time per case
plt.figure(figsize=(10, 5))
plt.bar(cases, times, color='#f39c12')
plt.xlabel('Test Case')
plt.ylabel('Time (seconds)')
plt.title('Extraction Time per Description')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('extraction_times.png', dpi=150)
plt.close()
print("Saved extraction_times.png")

# 3. Save detailed results to CSV
import csv
with open('extraction_results.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['Description', 'Expected Symptoms', 'Extracted Symptoms', 'Precision', 'Recall', 'F1', 'Time (s)'])
    for r in results:
        writer.writerow([r['description'], ', '.join(r['expected']), ', '.join(r['extracted']), 
                         f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1']:.2f}", f"{r['time']:.2f}"])

print("Saved extraction_results.csv")
print("\n✅ Extraction model evaluation complete.")