# prediction_routes.py – Pure rule‑based prediction (no ML)

class PredictionRoutes:
    def __init__(self, db=None):
        self.db = db
        print("✅ PredictionRoutes initialized (rule‑based engine)")

        # Fallback specialist mapping for individual symptoms
        self.symptom_specialist = {
            'fever': 'General Physician', 'cough': 'Pulmonologist',
            'headache': 'Neurologist', 'chest pain': 'Cardiologist',
            'abdominal pain': 'Gastroenterologist', 'joint pain': 'Rheumatologist',
            'back pain': 'Orthopedic Surgeon', 'rash': 'Dermatologist',
            'anxiety': 'Psychiatrist', 'frequent urination': 'Urologist',
            'blurred vision': 'Ophthalmologist', 'fatigue': 'General Physician'
        }

    def predict(self, symptoms):
        """
        Predict disease and specialist using rule‑based matching.
        """
        print(f"🔍 Predicting with symptoms: {symptoms}")
        if not symptoms:
            return self._fallback_predict([], 'General Physician')

        # Normalize symptoms
        norm_symptoms = [s.lower().strip() for s in symptoms]

        # Rule‑based disease matching (full map)
        return self._fallback_predict(norm_symptoms, self._get_specialist_from_symptoms(norm_symptoms))

    def _fallback_predict(self, symptoms, default_specialist):
        """Comprehensive disease‑symptom matcher (60+ patterns)"""
        disease_map = [
            # Respiratory & Infectious
            {'symptoms': ['fever', 'cough', 'fatigue', 'body aches', 'chills'], 'disease': 'Influenza (Flu)', 'confidence': 85, 'specialist': 'General Physician'},
            {'symptoms': ['sore throat', 'cough', 'runny nose', 'nasal congestion', 'fever'], 'disease': 'Common Cold', 'confidence': 80, 'specialist': 'General Physician'},
            {'symptoms': ['cough', 'shortness of breath', 'wheezing', 'chest tightness'], 'disease': 'Asthma', 'confidence': 88, 'specialist': 'Pulmonologist'},
            {'symptoms': ['fever', 'cough', 'shortness of breath', 'difficulty breathing', 'loss of smell'], 'disease': 'COVID-19', 'confidence': 85, 'specialist': 'Pulmonologist'},
            {'symptoms': ['sore throat', 'fever', 'swollen lymph nodes', 'fatigue'], 'disease': 'Strep Throat', 'confidence': 82, 'specialist': 'General Physician'},
            {'symptoms': ['fever', 'cough', 'sputum production', 'chest pain', 'difficulty breathing'], 'disease': 'Pneumonia', 'confidence': 84, 'specialist': 'Pulmonologist'},
            {'symptoms': ['nasal congestion', 'facial pain', 'facial pressure', 'headache', 'nasal discharge'], 'disease': 'Sinusitis', 'confidence': 83, 'specialist': 'ENT Specialist'},
            {'symptoms': ['cough', 'wheezing', 'shortness of breath', 'chest tightness'], 'disease': 'Bronchitis', 'confidence': 80, 'specialist': 'Pulmonologist'},
            {'symptoms': ['fever', 'rash', 'joint pain', 'headache', 'body aches'], 'disease': 'Dengue Fever', 'confidence': 78, 'specialist': 'General Physician'},
            {'symptoms': ['fever', 'cough', 'runny nose', 'red eyes', 'rash'], 'disease': 'Measles', 'confidence': 75, 'specialist': 'General Physician'},
            {'symptoms': ['ear pain', 'ear discharge', 'hearing loss', 'fever'], 'disease': 'Ear Infection', 'confidence': 82, 'specialist': 'ENT Specialist'},
            # Neurological
            {'symptoms': ['headache', 'nausea', 'dizziness', 'sensitivity to light', 'vision problems'], 'disease': 'Migraine', 'confidence': 85, 'specialist': 'Neurologist'},
            {'symptoms': ['headache', 'confusion', 'fever', 'stiffness', 'sensitivity to light'], 'disease': 'Meningitis', 'confidence': 88, 'specialist': 'Neurologist'},
            {'symptoms': ['weakness', 'numbness', 'facial weakness', 'vision problems', 'confusion'], 'disease': 'Stroke', 'confidence': 90, 'specialist': 'Neurologist'},
            {'symptoms': ['tremors', 'stiffness', 'slowness of movement', 'balance issues'], 'disease': "Parkinson's Disease", 'confidence': 75, 'specialist': 'Neurologist'},
            {'symptoms': ['memory problems', 'confusion', 'difficulty speaking', 'personality changes'], 'disease': "Alzheimer's Disease", 'confidence': 72, 'specialist': 'Neurologist'},
            {'symptoms': ['seizures', 'confusion', 'loss of consciousness', 'muscle twitching'], 'disease': 'Epilepsy', 'confidence': 78, 'specialist': 'Neurologist'},
            # Gastrointestinal
            {'symptoms': ['nausea', 'vomiting', 'diarrhea', 'abdominal pain', 'fever'], 'disease': 'Gastroenteritis', 'confidence': 88, 'specialist': 'Gastroenterologist'},
            {'symptoms': ['heartburn', 'regurgitation', 'chest pain', 'difficulty swallowing'], 'disease': 'GERD', 'confidence': 85, 'specialist': 'Gastroenterologist'},
            {'symptoms': ['abdominal pain', 'bloating', 'constipation', 'diarrhea', 'cramping'], 'disease': 'IBS', 'confidence': 75, 'specialist': 'Gastroenterologist'},
            {'symptoms': ['jaundice', 'abdominal pain', 'fatigue', 'dark urine', 'loss of appetite'], 'disease': 'Hepatitis', 'confidence': 82, 'specialist': 'Gastroenterologist'},
            {'symptoms': ['bloody stool', 'abdominal pain', 'weight loss', 'diarrhea', 'fatigue'], 'disease': 'IBD', 'confidence': 78, 'specialist': 'Gastroenterologist'},
            {'symptoms': ['constipation', 'bloating', 'abdominal pain', 'straining'], 'disease': 'Constipation', 'confidence': 80, 'specialist': 'Gastroenterologist'},
            # Cardiovascular
            {'symptoms': ['chest pain', 'shortness of breath', 'arm pain', 'jaw pain', 'sweating'], 'disease': 'Heart Attack', 'confidence': 88, 'specialist': 'Cardiologist'},
            {'symptoms': ['palpitations', 'irregular heartbeat', 'dizziness', 'chest pain'], 'disease': 'Arrhythmia', 'confidence': 80, 'specialist': 'Cardiologist'},
            {'symptoms': ['leg swelling', 'shortness of breath', 'fatigue', 'coughing up blood'], 'disease': 'Heart Failure', 'confidence': 82, 'specialist': 'Cardiologist'},
            {'symptoms': ['high blood pressure', 'headache', 'dizziness', 'vision problems'], 'disease': 'Hypertension', 'confidence': 75, 'specialist': 'Cardiologist'},
            {'symptoms': ['leg pain', 'leg swelling', 'warmth of skin', 'redness'], 'disease': 'DVT', 'confidence': 78, 'specialist': 'Cardiologist'},
            # Musculoskeletal
            {'symptoms': ['joint pain', 'stiffness in joints', 'swelling in joints', 'fatigue'], 'disease': 'Rheumatoid Arthritis', 'confidence': 82, 'specialist': 'Rheumatologist'},
            {'symptoms': ['back pain', 'leg pain', 'numbness', 'tingling'], 'disease': 'Sciatica', 'confidence': 78, 'specialist': 'Orthopedic Surgeon'},
            {'symptoms': ['joint pain', 'stiffness', 'swelling', 'age over 50'], 'disease': 'Osteoarthritis', 'confidence': 80, 'specialist': 'Orthopedic Surgeon'},
            {'symptoms': ['back pain', 'neck pain', 'stiffness', 'muscle pain'], 'disease': 'Muscle Strain', 'confidence': 75, 'specialist': 'Orthopedic Surgeon'},
            {'symptoms': ['joint pain', 'fever', 'rash', 'fatigue', 'sun sensitivity'], 'disease': 'Lupus', 'confidence': 70, 'specialist': 'Rheumatologist'},
            # Dermatological
            {'symptoms': ['rash', 'itching', 'dry skin', 'redness', 'scaling'], 'disease': 'Eczema', 'confidence': 85, 'specialist': 'Dermatologist'},
            {'symptoms': ['rash', 'itching', 'redness', 'dry patches', 'scaling'], 'disease': 'Psoriasis', 'confidence': 82, 'specialist': 'Dermatologist'},
            {'symptoms': ['rash', 'itching', 'redness', 'swelling', 'hives'], 'disease': 'Allergic Reaction', 'confidence': 80, 'specialist': 'Allergist'},
            {'symptoms': ['hair loss', 'scalp itching', 'scaling', 'bald patches'], 'disease': 'Alopecia', 'confidence': 75, 'specialist': 'Dermatologist'},
            {'symptoms': ['skin redness', 'swelling', 'warmth', 'painful skin'], 'disease': 'Cellulitis', 'confidence': 78, 'specialist': 'Dermatologist'},
            # Mental Health
            {'symptoms': ['low mood', 'loss of interest', 'sleep disturbances', 'fatigue', 'anxiety'], 'disease': 'Depression', 'confidence': 85, 'specialist': 'Psychiatrist'},
            {'symptoms': ['anxiety', 'restlessness', 'irritability', 'panic attacks', 'fear'], 'disease': 'Anxiety Disorder', 'confidence': 83, 'specialist': 'Psychiatrist'},
            {'symptoms': ['panic attacks', 'fear', 'sweating', 'rapid heartbeat', 'dizziness'], 'disease': 'Panic Disorder', 'confidence': 80, 'specialist': 'Psychiatrist'},
            {'symptoms': ['low mood', 'fatigue', 'sleep disturbances', 'loss of interest', 'weight changes'], 'disease': 'Major Depression', 'confidence': 82, 'specialist': 'Psychiatrist'},
            {'symptoms': ['mood swings', 'irritability', 'impulsivity', 'hyperactivity'], 'disease': 'Bipolar Disorder', 'confidence': 75, 'specialist': 'Psychiatrist'},
            {'symptoms': ['inattention', 'hyperactivity', 'impulsivity', 'difficulty focusing'], 'disease': 'ADHD', 'confidence': 78, 'specialist': 'Psychiatrist'},
            # Genitourinary
            {'symptoms': ['frequent urination', 'painful urination', 'urgency', 'lower abdominal pain'], 'disease': 'UTI', 'confidence': 88, 'specialist': 'Urologist'},
            {'symptoms': ['blood in urine', 'back pain', 'frequent urination', 'painful urination'], 'disease': 'Kidney Stones', 'confidence': 82, 'specialist': 'Urologist'},
            {'symptoms': ['vaginal discharge', 'vaginal itching', 'vaginal odor', 'pelvic pain'], 'disease': 'Vaginal Infection', 'confidence': 85, 'specialist': 'Gynecologist'},
            {'symptoms': ['heavy menstrual bleeding', 'painful periods', 'pelvic pain', 'irregular periods'], 'disease': 'Menstrual Disorder', 'confidence': 78, 'specialist': 'Gynecologist'},
            {'symptoms': ['erectile dysfunction', 'low libido', 'difficulty urinating', 'weak urine stream'], 'disease': 'Prostate Issues', 'confidence': 75, 'specialist': 'Urologist'},
            # Eye & Vision
            {'symptoms': ['blurred vision', 'eye pain', 'eye redness', 'sensitivity to light', 'vision loss'], 'disease': 'Conjunctivitis', 'confidence': 85, 'specialist': 'Ophthalmologist'},
            {'symptoms': ['blurred vision', 'floaters', 'flashes of light', 'vision loss'], 'disease': 'Retinal Detachment', 'confidence': 82, 'specialist': 'Ophthalmologist'},
            {'symptoms': ['dry eyes', 'eye itching', 'gritty sensation', 'eye redness'], 'disease': 'Dry Eye Syndrome', 'confidence': 80, 'specialist': 'Ophthalmologist'},
            {'symptoms': ['blurred vision', 'halos around lights', 'eye pain', 'vision loss'], 'disease': 'Glaucoma', 'confidence': 78, 'specialist': 'Ophthalmologist'},
            # Metabolic & Endocrine
            {'symptoms': ['increased thirst', 'frequent urination', 'weight loss', 'fatigue', 'increased hunger'], 'disease': 'Diabetes', 'confidence': 85, 'specialist': 'Endocrinologist'},
            {'symptoms': ['weight gain', 'fatigue', 'cold intolerance', 'hair thinning', 'dry skin'], 'disease': 'Hypothyroidism', 'confidence': 82, 'specialist': 'Endocrinologist'},
            {'symptoms': ['weight loss', 'palpitations', 'heat intolerance', 'sweating', 'tremors'], 'disease': 'Hyperthyroidism', 'confidence': 80, 'specialist': 'Endocrinologist'},
            # Hematological
            {'symptoms': ['fatigue', 'weakness', 'pale skin', 'shortness of breath', 'dizziness'], 'disease': 'Anemia', 'confidence': 85, 'specialist': 'Hematologist'},
            {'symptoms': ['easy bruising', 'bleeding', 'fatigue', 'swollen lymph nodes', 'fever'], 'disease': 'Blood Disorder', 'confidence': 70, 'specialist': 'Hematologist'},
            {'symptoms': ['unexplained weight loss', 'fatigue', 'night sweats', 'swollen lymph nodes', 'fever'], 'disease': 'Lymphoma', 'confidence': 65, 'specialist': 'Oncologist'},
        ]

        best_match = None
        best_score = 0
        for disease_info in disease_map:
            disease_symptoms = [s.lower() for s in disease_info['symptoms']]
            matches = sum(1 for s in symptoms if s in disease_symptoms)
            if matches > 0:
                score = (matches / len(disease_symptoms)) * 100
                if score > best_score:
                    best_score = score
                    best_match = disease_info

        if best_match and best_score >= 40:
            disease = best_match['disease']
            confidence = min(95, max(40, int(best_match['confidence'] * (best_score / 100))))
            specialist = best_match['specialist']
        else:
            disease = "General Illness"
            confidence = 55
            specialist = default_specialist

        doctors = self.find_doctors_by_specialization(specialist)
        return {
            'disease': disease,
            'confidence': confidence,
            'specialist': specialist,
            'doctors': doctors
        }

    def _get_specialist_from_symptoms(self, symptoms):
        for sym in symptoms:
            if sym in self.symptom_specialist:
                return self.symptom_specialist[sym]
        return 'General Physician'

    def find_doctors_by_specialization(self, specialization):
        if not self.db:
            return []
        try:
            cursor = self.db.get_connection().cursor(dictionary=True)
            cursor.execute("""
                SELECT id, name, hospital, qualification, specialization, timings
                FROM doctors 
                WHERE LOWER(specialization) LIKE LOWER(%s) AND is_available = TRUE
                LIMIT 5
            """, (f'%{specialization}%',))
            doctors = cursor.fetchall()
            cursor.close()
            return doctors
        except Exception as e:
            print(f"Error finding doctors: {e}")
            return []