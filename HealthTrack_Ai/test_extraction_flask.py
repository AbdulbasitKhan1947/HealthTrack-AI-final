# test_extraction_flask.py
import requests
import time
import matplotlib.pyplot as plt
import numpy as np
import csv

# ============================================
# Test cases (same as before)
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
# Method 1: Call Flask endpoint directly (requires authentication)
# ============================================
def extract_via_flask(description, session_cookie=None):
    cookies = {}
    if session_cookie:
        cookies['session'] = session_cookie
    try:
        resp = requests.post(
            "http://localhost:5000/extract-symptoms",
            json={"description": description},
            headers={"Content-Type": "application/json"},
            cookies=cookies,
            timeout=30
        )
        if resp.status_code == 200:
            data = resp.json()
            return [s['key'] for s in data.get('symptoms', [])]
        else:
            print(f"HTTP {resp.status_code}: {resp.text}")
            return []
    except Exception as e:
        print(f"Request error: {e}")
        return []

# ============================================
# Method 2: Use Flask test client (bypasses login)
# ============================================
def extract_via_test_client(description):
    from app import app as flask_app
    with flask_app.test_client() as client:
        # Set a dummy user session to bypass @login_required
        with client.session_transaction() as sess:
            sess['user_id'] = 1  # assume a valid user id exists in DB
        resp = client.post('/extract-symptoms', json={"description": description})
        if resp.status_code == 200:
            data = resp.get_json()
            return [s['key'] for s in data.get('symptoms', [])]
        else:
            print(f"Test client error {resp.status_code}: {resp.get_data(as_text=True)}")
            return []

# ============================================
# Choose method: 'flask' (needs running server and cookie) or 'test_client'
# ============================================
METHOD = 'test_client'  # change to 'flask' if you have a session cookie

if METHOD == 'flask':
    # You need to obtain a session cookie from a logged‑in browser session.
    session_cookie = "your_session_cookie_here"  # replace with actual cookie
    extract_func = lambda d: extract_via_flask(d, session_cookie)
else:
    extract_func = extract_via_test_client

# ============================================
# Run evaluation
# ============================================
results = []
times = []
print("Testing symptom extraction via Flask endpoint...\n")
for desc, expected in test_cases:
    start = time.time()
    extracted = extract_func(desc)
    elapsed = time.time() - start
    times.append(elapsed)
    
    expected_set = set(expected)
    extracted_set = set(extracted)
    tp = len(expected_set & extracted_set)
    fp = len(extracted_set - expected_set)
    fn = len(expected_set - extracted_set)
    precision = tp / (tp + fp) if (tp+fp) > 0 else 0
    recall = tp / (tp + fn) if (tp+fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision+recall) > 0 else 0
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
    print(f"  P={precision:.2f} R={recall:.2f} F1={f1:.2f} Time={elapsed:.2f}s\n")

# Overall averages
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

# Generate graphs
cases = [f"Case {i+1}" for i in range(len(test_cases))]
x = np.arange(len(cases))
width = 0.25

plt.figure(figsize=(12, 6))
plt.bar(x - width, [r['precision'] for r in results], width, label='Precision', color='#2ecc71')
plt.bar(x, [r['recall'] for r in results], width, label='Recall', color='#3498db')
plt.bar(x + width, [r['f1'] for r in results], width, label='F1-score', color='#e74c3c')
plt.xlabel('Test Case')
plt.ylabel('Score')
plt.title('Symptom Extraction Performance (Hybrid System)')
plt.xticks(x, cases, rotation=45)
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig('extraction_performance_hybrid.png', dpi=150)
plt.close()

plt.figure(figsize=(10, 5))
plt.bar(cases, times, color='#f39c12')
plt.xlabel('Test Case')
plt.ylabel('Time (seconds)')
plt.title('Extraction Time per Description (Hybrid System)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('extraction_times_hybrid.png', dpi=150)
plt.close()

with open('extraction_results_hybrid.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['Description', 'Expected', 'Extracted', 'Precision', 'Recall', 'F1', 'Time (s)'])
    for r in results:
        writer.writerow([r['description'], ', '.join(r['expected']), ', '.join(r['extracted']),
                         f"{r['precision']:.2f}", f"{r['recall']:.2f}", f"{r['f1']:.2f}", f"{r['time']:.2f}"])

print("\n✅ Graphs saved: extraction_performance_hybrid.png, extraction_times_hybrid.png")
print("✅ CSV saved: extraction_results_hybrid.csv")