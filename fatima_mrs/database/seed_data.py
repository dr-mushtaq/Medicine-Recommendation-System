"""
Seed database with comprehensive medical data.
"""
import os
import sys
from dotenv import load_dotenv

load_dotenv()

# Comprehensive medical data
DISEASES_DATA = [
    # Respiratory
    {"name": "Common Cold", "description": "Viral infection of upper respiratory tract", "symptoms": ["cough", "runny nose", "sore throat", "sneezing", "nasal congestion"], "icd_code": "J00"},
    {"name": "Asthma", "description": "Chronic respiratory disease", "symptoms": ["shortness of breath", "wheezing", "chest tightness", "cough", "breathing difficulty"], "icd_code": "J45"},
    {"name": "Bronchitis", "description": "Inflammation of bronchial tubes", "symptoms": ["persistent cough", "mucus production", "fatigue", "shortness of breath", "chest discomfort"], "icd_code": "J20"},
    {"name": "Pneumonia", "description": "Lung infection", "symptoms": ["cough", "chest pain", "fever", "shortness of breath", "fatigue"], "icd_code": "J18"},
    {"name": "Sinusitis", "description": "Sinus inflammation", "symptoms": ["nasal congestion", "facial pain", "headache", "runny nose", "cough"], "icd_code": "J32"},

    # Gastrointestinal
    {"name": "Gastroenteritis", "description": "Stomach flu", "symptoms": ["nausea", "vomiting", "diarrhea", "stomach pain", "fever"], "icd_code": "K08"},
    {"name": "GERD", "description": "Acid reflux", "symptoms": ["heartburn", "chest pain", "acid taste", "regurgitation", "difficulty swallowing"], "icd_code": "K21"},
    {"name": "Irritable Bowel Syndrome", "description": "IBS disorder", "symptoms": ["abdominal pain", "diarrhea", "constipation", "bloating", "cramping"], "icd_code": "K58"},
    {"name": "Appendicitis", "description": "Appendix inflammation", "symptoms": ["lower abdominal pain", "fever", "nausea", "vomiting", "loss of appetite"], "icd_code": "K35"},

    # Cardiovascular
    {"name": "Chest Pain", "description": "Angina or heart-related pain", "symptoms": ["chest pain", "shortness of breath", "arm pain", "jaw pain", "sweating"], "icd_code": "R07"},
    {"name": "Hypertension", "description": "High blood pressure", "symptoms": ["headache", "dizziness", "shortness of breath", "chest pain", "nosebleed"], "icd_code": "I10"},
    {"name": "Heart Attack", "description": "Myocardial infarction", "symptoms": ["severe chest pain", "arm pain", "shortness of breath", "sweating", "nausea"], "icd_code": "I21"},

    # Neurological
    {"name": "Migraine", "description": "Severe headache disorder", "symptoms": ["headache", "nausea", "sensitivity to light", "vomiting", "visual disturbances"], "icd_code": "G43"},
    {"name": "Tension Headache", "description": "Muscle tension headache", "symptoms": ["headache", "neck stiffness", "shoulder pain", "stress", "mild pain"], "icd_code": "G44"},
    {"name": "Dizziness", "description": "Vertigo or dizziness", "symptoms": ["dizziness", "spinning", "loss of balance", "nausea", "weakness"], "icd_code": "R42"},

    # Infectious
    {"name": "Viral Fever", "description": "Fever caused by viral infection", "symptoms": ["fever", "headache", "body pain", "fatigue", "chills"], "icd_code": "B99"},
    {"name": "Flu", "description": "Influenza infection", "symptoms": ["fever", "cough", "body pain", "fatigue", "headache"], "icd_code": "J10"},
    {"name": "COVID-19", "description": "Coronavirus disease", "symptoms": ["fever", "cough", "fatigue", "loss of taste", "loss of smell"], "icd_code": "U07.1"},
    {"name": "Urinary Tract Infection", "description": "UTI infection", "symptoms": ["painful urination", "frequent urination", "cloudy urine", "lower abdominal pain", "fever"], "icd_code": "N39"},

    # Allergies
    {"name": "Allergic Rhinitis", "description": "Allergic nasal inflammation", "symptoms": ["runny nose", "sneezing", "itchy eyes", "nasal congestion", "itching"], "icd_code": "J30"},
    {"name": "Allergic Reaction", "description": "Allergic response", "symptoms": ["rash", "itching", "swelling", "difficulty breathing", "hives"], "icd_code": "T78"},

    # Dermatological
    {"name": "Dermatitis", "description": "Skin inflammation", "symptoms": ["rash", "itching", "redness", "dry skin", "blistering"], "icd_code": "L30"},
    {"name": "Eczema", "description": "Chronic skin condition", "symptoms": ["itching", "dry skin", "redness", "cracked skin", "rash"], "icd_code": "L20"},
    {"name": "Psoriasis", "description": "Autoimmune skin disease", "symptoms": ["red patches", "scaly skin", "itching", "burning", "thickness"], "icd_code": "L40"},

    # Musculoskeletal
    {"name": "Back Pain", "description": "Lower back pain", "symptoms": ["back pain", "stiffness", "reduced mobility", "muscle tension", "shooting pain"], "icd_code": "M54"},
    {"name": "Arthritis", "description": "Joint inflammation", "symptoms": ["joint pain", "stiffness", "swelling", "reduced mobility", "inflammation"], "icd_code": "M19"},
    {"name": "Muscle Strain", "description": "Muscle injury", "symptoms": ["muscle pain", "weakness", "bruising", "swelling", "limited movement"], "icd_code": "M62"},

    # Metabolic
    {"name": "Diabetes", "description": "Blood sugar disorder", "symptoms": ["increased thirst", "frequent urination", "fatigue", "weight loss", "slow healing"], "icd_code": "E11"},
    {"name": "Thyroid Disorder", "description": "Thyroid dysfunction", "symptoms": ["fatigue", "weight change", "temperature sensitivity", "mood changes", "hair loss"], "icd_code": "E03"},

    # Mental Health
    {"name": "Anxiety", "description": "Anxiety disorder", "symptoms": ["nervousness", "rapid heartbeat", "sweating", "trembling", "panic"], "icd_code": "F41"},
    {"name": "Depression", "description": "Depressive disorder", "symptoms": ["sadness", "fatigue", "loss of interest", "sleep problems", "hopelessness"], "icd_code": "F32"},
    {"name": "Insomnia", "description": "Sleep disorder", "symptoms": ["difficulty sleeping", "fatigue", "irritability", "difficulty concentrating", "daytime drowsiness"], "icd_code": "G47"},
    {"name": "Dehydration", "description": "Lack of fluids", "symptoms": ["thirst", "dry mouth", "fatigue", "dizziness", "reduced urination"], "icd_code": "E86"},
]

MEDICINES_DATA = [
    # Cold/Flu
    {"name": "Paracetamol", "disease": "Viral Fever", "dosage": "500mg every 4-6 hours", "fda": True},
    {"name": "Ibuprofen", "disease": "Viral Fever", "dosage": "400mg every 6-8 hours", "fda": True},
    {"name": "Aspirin", "disease": "Common Cold", "dosage": "500mg every 4-6 hours", "fda": True},
    {"name": "Cough Syrup", "disease": "Common Cold", "dosage": "10ml every 4-6 hours", "fda": True},
    {"name": "Oseltamivir", "disease": "Flu", "dosage": "75mg twice daily", "fda": True},

    # Respiratory
    {"name": "Albuterol", "disease": "Asthma", "dosage": "90mcg inhaled", "fda": True},
    {"name": "Fluticasone", "disease": "Asthma", "dosage": "110mcg inhaled twice daily", "fda": True},
    {"name": "Dextromethorphan", "disease": "Bronchitis", "dosage": "10-20mg every 4-6 hours", "fda": True},
    {"name": "Amoxicillin", "disease": "Pneumonia", "dosage": "500mg three times daily", "fda": True},

    # GI
    {"name": "Omeprazole", "disease": "GERD", "dosage": "20mg once daily", "fda": True},
    {"name": "Metronidazole", "disease": "Gastroenteritis", "dosage": "500mg three times daily", "fda": True},
    {"name": "Loperamide", "disease": "Gastroenteritis", "dosage": "2mg after bowel movement", "fda": True},

    # Neurological
    {"name": "Sumatriptan", "disease": "Migraine", "dosage": "50-100mg as needed", "fda": True},
    {"name": "Meclizine", "disease": "Dizziness", "dosage": "25-50mg every 4-6 hours", "fda": True},

    # Cardiovascular
    {"name": "Nitroglycerin", "disease": "Chest Pain", "dosage": "0.3-0.6mg sublingual", "fda": True},
    {"name": "Metoprolol", "disease": "Hypertension", "dosage": "50-100mg twice daily", "fda": True},

    # Allergy
    {"name": "Cetirizine", "disease": "Allergic Rhinitis", "dosage": "10mg once daily", "fda": True},
    {"name": "Loratadine", "disease": "Allergic Rhinitis", "dosage": "10mg once daily", "fda": True},
    {"name": "Epinephrine", "disease": "Allergic Reaction", "dosage": "0.3-0.5mg IM", "fda": True},

    # Mental Health
    {"name": "Sertraline", "disease": "Anxiety", "dosage": "50-200mg once daily", "fda": True},
    {"name": "Fluoxetine", "disease": "Depression", "dosage": "20-40mg once daily", "fda": True},
    {"name": "Melatonin", "disease": "Insomnia", "dosage": "0.5-5mg before bed", "fda": True},
]

SYMPTOM_MAPPINGS = [
    # Disease shortcuts (allow typing disease name as symptom)
    ("flu", "Flu", 0.95),
    ("cold", "Common Cold", 0.95),
    ("migraine", "Migraine", 0.95),
    ("asthma", "Asthma", 0.95),
    ("arthritis", "Arthritis", 0.95),
    ("anxiety", "Anxiety", 0.95),
    ("depression", "Depression", 0.95),
    ("high blood pressure", "Hypertension", 0.95),
    ("hypertension", "Hypertension", 0.95),
    ("heart attack", "Heart Attack", 0.95),
    ("uti", "Urinary Tract Infection", 0.9),
    ("gerd", "GERD", 0.9),
    ("ibs", "Irritable Bowel Syndrome", 0.9),

    # Respiratory
    ("fever", "Viral Fever", 0.95),
    ("fever", "Flu", 0.92),
    ("fever", "Pneumonia", 0.88),
    ("cough", "Common Cold", 0.9),
    ("cough", "Flu", 0.88),
    ("cough", "Bronchitis", 0.95),
    ("cough", "Pneumonia", 0.85),
    ("runny nose", "Common Cold", 0.95),
    ("runny nose", "Allergic Rhinitis", 0.85),
    ("sneezing", "Common Cold", 0.88),
    ("sneezing", "Allergic Rhinitis", 0.92),
    ("shortness of breath", "Asthma", 0.98),
    ("shortness of breath", "Pneumonia", 0.9),
    ("shortness of breath", "Chest Pain", 0.85),
    ("shortness of breath", "Heart Attack", 0.9),
    ("wheezing", "Asthma", 0.96),
    ("nasal congestion", "Allergic Rhinitis", 0.9),
    ("nasal congestion", "Sinusitis", 0.88),
    ("sore throat", "Common Cold", 0.9),
    ("chest tightness", "Asthma", 0.9),
    ("chest pain", "Chest Pain", 0.99),
    ("chest pain", "Heart Attack", 0.95),
    ("chest pain", "Pneumonia", 0.8),
    ("breathing difficulty", "Asthma", 0.95),

    # Gastrointestinal
    ("nausea", "Gastroenteritis", 0.85),
    ("nausea", "Migraine", 0.8),
    ("nausea", "Heart Attack", 0.8),
    ("vomiting", "Gastroenteritis", 0.88),
    ("vomiting", "Migraine", 0.75),
    ("diarrhea", "Gastroenteritis", 0.92),
    ("diarrhea", "Irritable Bowel Syndrome", 0.85),
    ("stomach pain", "Gastroenteritis", 0.9),
    ("abdominal pain", "Appendicitis", 0.85),
    ("abdominal pain", "Irritable Bowel Syndrome", 0.8),
    ("bloating", "Irritable Bowel Syndrome", 0.88),
    ("heartburn", "GERD", 0.95),
    ("acid reflux", "GERD", 0.95),

    # Neurological
    ("headache", "Migraine", 0.98),
    ("headache", "Tension Headache", 0.95),
    ("headache", "Viral Fever", 0.75),
    ("headache", "Sinusitis", 0.8),
    ("headache", "Hypertension", 0.7),
    ("sensitivity to light", "Migraine", 0.85),
    ("visual disturbances", "Migraine", 0.85),
    ("dizziness", "Dizziness", 0.98),
    ("dizziness", "Hypertension", 0.8),
    ("spinning", "Dizziness", 0.92),
    ("loss of balance", "Dizziness", 0.9),
    ("vertigo", "Dizziness", 0.95),

    # Systemic
    ("body pain", "Viral Fever", 0.88),
    ("body pain", "Flu", 0.85),
    ("fatigue", "Viral Fever", 0.8),
    ("fatigue", "Flu", 0.85),
    ("fatigue", "Diabetes", 0.75),
    ("fatigue", "Thyroid Disorder", 0.8),
    ("fatigue", "Depression", 0.85),
    ("fatigue", "Bronchitis", 0.8),
    ("chills", "Viral Fever", 0.9),
    ("chills", "Flu", 0.88),

    # Cardiovascular
    ("arm pain", "Heart Attack", 0.85),
    ("arm pain", "Chest Pain", 0.8),
    ("sweating", "Heart Attack", 0.9),
    ("sweating", "Anxiety", 0.8),
    ("jaw pain", "Heart Attack", 0.8),
    ("jaw pain", "Chest Pain", 0.75),
    ("palpitations", "Anxiety", 0.85),
    ("rapid heartbeat", "Anxiety", 0.9),
    ("trembling", "Anxiety", 0.85),
    ("panic", "Anxiety", 0.88),

    # Urinary
    ("painful urination", "Urinary Tract Infection", 0.95),
    ("frequent urination", "Urinary Tract Infection", 0.9),
    ("frequent urination", "Diabetes", 0.85),

    # Allergy/Skin
    ("rash", "Allergic Reaction", 0.9),
    ("rash", "Dermatitis", 0.88),
    ("itching", "Allergic Rhinitis", 0.85),
    ("itching", "Dermatitis", 0.92),
    ("itching", "Eczema", 0.95),
    ("swelling", "Allergic Reaction", 0.85),

    # Mental Health
    ("loss of taste", "COVID-19", 0.9),
    ("loss of smell", "COVID-19", 0.9),
    ("sadness", "Depression", 0.9),
    ("difficulty sleeping", "Insomnia", 0.95),
    ("thirst", "Dehydration", 0.9),
    ("thirst", "Diabetes", 0.85),
    ("dry mouth", "Dehydration", 0.92),
    ("nervousness", "Anxiety", 0.9),
    ("insomnia", "Insomnia", 0.95),
]

def seed_database():
    """Seed database with comprehensive medical data."""
    try:
        import psycopg2

        conn = psycopg2.connect(os.getenv("DATABASE_URL"))
        cursor = conn.cursor()

        print(f"Seeding {len(DISEASES_DATA)} diseases...")
        for disease in DISEASES_DATA:
            cursor.execute("""
                INSERT INTO diseases (disease_name, description, symptoms, icd_code)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (disease_name) DO NOTHING
            """, (disease["name"], disease["description"], disease["symptoms"], disease["icd_code"]))
        conn.commit()

        print(f"Seeding {len(MEDICINES_DATA)} medicines...")
        for medicine in MEDICINES_DATA:
            cursor.execute("""
                SELECT disease_id FROM diseases WHERE disease_name = %s
            """, (medicine["disease"],))
            result = cursor.fetchone()
            if result:
                disease_id = result[0]
                cursor.execute("""
                    INSERT INTO medicines (medicine_name, disease_id, dosage_guidelines, fda_approved)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                """, (medicine["name"], disease_id, medicine["dosage"], medicine["fda"]))
        conn.commit()

        print(f"Seeding {len(SYMPTOM_MAPPINGS)} symptom mappings...")
        for symptom, disease_name, confidence in SYMPTOM_MAPPINGS:
            cursor.execute("""
                SELECT disease_id FROM diseases WHERE disease_name = %s
            """, (disease_name,))
            result = cursor.fetchone()
            if result:
                disease_id = result[0]
                cursor.execute("""
                    INSERT INTO symptom_disease_mapping (symptom, disease_id, confidence)
                    VALUES (%s, %s, %s)
                    ON CONFLICT DO NOTHING
                """, (symptom, disease_id, confidence))
        conn.commit()

        cursor.close()
        conn.close()
        print("✓ Database seeding completed successfully!")
        print(f"  - {len(DISEASES_DATA)} diseases")
        print(f"  - {len(MEDICINES_DATA)} medicines")
        print(f"  - {len(SYMPTOM_MAPPINGS)} symptom mappings")

    except Exception as e:
        print(f"✗ Error seeding database: {e}")
        sys.exit(1)

if __name__ == "__main__":
    seed_database()
