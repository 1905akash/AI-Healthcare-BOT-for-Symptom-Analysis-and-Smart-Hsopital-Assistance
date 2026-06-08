import pandas as pd
import numpy as np
from sklearn import preprocessing
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.svm import SVC
from flask import Flask, render_template, request, jsonify
import json
import os
import re
import csv
import time
import threading
import urllib.parse
import urllib.request
import ssl
from difflib import get_close_matches

# Global SSL context for macOS compatibility
try:
    ssl_context = ssl._create_unverified_context()
except Exception:
    ssl_context = None

app = Flask(__name__)

# --- ML Model Initialization (Copied from chat_bot.py) ---
TREE_UNDEFINED = -2
training = pd.read_csv('Training.csv')
testing = pd.read_csv('Testing.csv')
cols = training.columns
cols = cols[:-1]
x = training[cols]
y = training['prognosis']

le = preprocessing.LabelEncoder()
le.fit(y)
y = le.transform(y)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)

clf1 = DecisionTreeClassifier()
clf = clf1.fit(x_train, y_train)

model = SVC(probability=True)
model.fit(x_train, y_train)

reduced_data = training.groupby(training['prognosis']).max()

# --- Dictionaries (Copied from chat_bot.py) ---
severityDictionary = {}
description_list = {}
precautionDictionary = {}
medicineDictionary = {}
symptomMedicineDictionary = {}
ayurvedicRemedyDictionary = {}

DISEASE_SPECIALTY = {
    'Typhoid': 'General Physician', 'Fever': 'General Physician', 'Diabetes': 'Endocrinologist',
    'Hypertension': 'Cardiologist', 'Heart attack': 'Cardiologist', 'Migraine': 'Neurologist',
    'Asthma': 'Pulmonologist', 'COVID-19': 'General Physician', 'Allergy': 'Allergist',
    'Dermatitis': 'Dermatologist'
}

def load_data():
    global severityDictionary, description_list, precautionDictionary
    # Load Descriptions
    try:
        with open('symptom_Description.csv') as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                description_list[row[0]] = row[1]
    except Exception: pass
    
    # Load Severity
    try:
        with open('symptom_severity.csv') as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                severityDictionary[row[0]] = int(row[1])
    except Exception: pass

    # Load Precautions
    try:
        with open('symptom_precaution.csv') as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                precautionDictionary[row[0]] = [row[1], row[2], row[3], row[4]]
    except Exception: pass

    # Populate Medicine Dictionaries
    ayurvedicRemedyDictionary.update({
        'fever': ['Giloy Ghan Vati', 'Tulsi & Ginger tea', 'Maha Sudarshan Churna'],
        'cough': ['Sitopaladi Churna with Honey', 'Ginger-Tulsi juice', 'Licorice (Mulethi) sticks'],
        'headache': ['Brahmi Vati', 'Peppermint oil', 'Anu Taila nasal drops'],
        'runny_nose': ['Turmeric milk', 'Steam with Eucalyptus', 'Triphala Churna'],
        'sore_throat': ['Gargle with Salt & Turmeric', 'Honey with Black Pepper', 'Khadiradi Vati'],
        'diarrhoea': ['Bilwadi Churna with Buttermilk', 'Kutajghan Vati', 'Ginger water'],
        'acidity': ['Avipattikar Churna', 'Amla juice', 'Fennel (Saunf) seeds'],
        'nausea': ['Elaichi (Cardamom) chewing', 'Lemon with Ginger & Honey', 'Jeera water'],
        'body_pain': ['Ashwagandha powder with milk', 'Maha Narayan oil massage', 'Turmeric milk'],
        'fatigue': ['Chyawanprash', 'Ashwagandha Arishta', 'Shatavari'],
        'indigestion': ['Hingwashtak Churna', 'Ginger-Lemon-Salt mix', 'Ajwain with Black Salt'],
    })
    
    medicineDictionary.update({
        'fungal_infection': ['Clotrimazole cream', 'Fluconazole', 'Keep area dry'],
        'allergy': ['Cetirizine', 'Loratadine', 'Avoid allergens'],
        'gerd': ['Omeprazole', 'Pantoprazole', 'Antacid'],
        'chronic_cholestasis': ['Ursodeoxycholic acid', 'Cholestyramine'],
        'drug_reaction': ['Stop suspected drug', 'Cetirizine', 'Consult doctor immediately'],
        'peptic_ulcer_diseae': ['Omeprazole', 'Antacid', 'Avoid spicy food'],
        'aids': ['Consult specialist', 'Antiretroviral therapy (ART)'],
        'diabetes': ['Metformin', 'Insulin (if prescribed)', 'Monitor blood sugar'],
        'gastroenteritis': ['ORS', 'Zinc supplement', 'Probiotics'],
        'bronchial_asthma': ['Salbutamol inhaler', 'Fluticasone', 'Avoid triggers'],
        'hypertension': ['Amlodipine', 'Telmisartan', 'Low salt diet'],
        'migraine': ['Paracetamol', 'Ibuprofen', 'Naproxen'],
        'cervical_spondylosis': ['Paracetamol', 'Ibuprofen', 'Neck exercises'],
        'paralysis_(brain_hemorrhage)': ['Emergency care', 'Physiotherapy'],
        'jaundice': ['Hydration', 'Rest', 'Avoid fatty food'],
        'malaria': ['Artemether', 'Lumefantrine', 'Consult doctor'],
        'chicken_pox': ['Paracetamol', 'Calamine lotion', 'Acyclovir (if prescribed)'],
        'dengue': ['Paracetamol (NO Ibuprofen)', 'Hydration', 'Monitor platelets'],
        'typhoid': ['Azithromycin', 'Ceftriaxone', 'Consult doctor'],
        'hepatitis_a': ['Rest', 'Hydration', 'Avoid alcohol'],
        'hepatitis_b': ['Tenofovir', 'Entecavir', 'Specialist care'],
        'hepatitis_c': ['Sofosbuvir', 'Velpatasvir'],
        'hepatitis_d': ['Pegylated interferon-alpha'],
        'hepatitis_e': ['Rest', 'Hydration'],
        'alcoholic_hepatitis': ['Stop alcohol', 'Corticosteroids'],
        'tuberculosis': ['Rifampicin', 'Isoniazid', 'Pyrazinamide', 'Ethambutol'],
        'common_cold': ['Paracetamol', 'Cetirizine', 'Dextromethorphan syrup'],
        'pneumonia': ['Amoxicillin', 'Azithromycin', 'Hydration'],
        'dimorphic_hemmorhoids(piles)': ['Laxatives', 'Sitz bath', 'Fiber rich diet'],
        'heart_attack': ['Emergency (911/108)', 'Aspirin (chewable)', 'Nitroglycerin'],
        'varicose_veins': ['Compression stockings', 'Exercise'],
        'hypothyroidism': ['Levothyroxine'],
        'hyperthyroidism': ['Methimazole', 'Propylthiouracil'],
        'hypoglycemia': ['Glucose tablets', 'Fruit juice'],
        'osteoarthritis': ['Paracetamol', 'Ibuprofen', 'Weight management'],
        'arthritis': ['Methotrexate', 'Ibuprofen', 'Physiotherapy'],
        '(vertigo)_paroymsal__positional_vertigo': ['Epley maneuver', 'Betahistine'],
        'acne': ['Benzoyl peroxide', 'Salicylic acid', 'Adapalene'],
        'urinary_tract_infection': ['Nitrofurantoin', 'Ciprofloxacin', 'Hydration'],
        'psoriasis': ['Coal tar', 'Salicylic acid', 'Corticosteroid cream'],
        'impetigo': ['Mupirocin ointment', 'Cephalexin'],
        'fever': ['Paracetamol', 'Ibuprofen', 'Rest'],
        'flu': ['Paracetamol', 'Rest + fluids', 'Honey/lozenges'],
    })

def age_dose_note(key, age):
    if age is None: return ""
    try:
        age_val = int(age)
        if age_val < 12:
            if key == 'paracetamol': return " Pediatric: 10–15 mg/kg/dose every 6–8h; max 60 mg/kg/day."
            if key == 'ibuprofen': return " Pediatric: 5–10 mg/kg/dose every 6–8h; avoid under 6 months."
            if key == 'cetirizine': return " Pediatric (2–6y: 2.5 mg; 6y+: 5 mg) per label dosing."
            if key == 'loratadine': return " Pediatric (2–6y: 5 mg; 6y+: 10 mg) per label dosing."
            if key == 'simethicone': return " Pediatric (Infant: 20 mg; 2–12y: 40 mg) per label dosing."
            if key in {'omeprazole','pantoprazole','pseudoephedrine','dextromethorphan','guaifenesin'}:
                return " Pediatric use only per clinician advice; avoid in infants."
            if key == 'aspirin': return " WARNING: Avoid in children/teens (Reye's syndrome risk)."
            if key == 'naproxen': return " Not typically recommended under 12y without clinician advice."
        elif age_val >= 65:
            if key in {'ibuprofen','naproxen','aspirin'}: return " Use lowest effective dose; higher risk of GI/renal complications in elderly."
            if key == 'paracetamol': return " Use lowest effective dose; monitor total daily intake (max 3g for elderly)."
            if key in {'omeprazole','pantoprazole'}: return " Review long-term use with clinician; risk of bone density issues."
    except Exception: pass
    return ""

def get_medicines_for(name, age=None):
    if not name: return []
    n = str(name).strip().lower().replace(' ', '_')
    
    # 1. Try direct lookup in medicineDictionary
    res = medicineDictionary.get(n, [])
    
    # 2. If not found, try fuzzy matching against keys
    if not res:
        matches = get_close_matches(n, list(medicineDictionary.keys()), n=1, cutoff=0.7)
        if matches:
            res = medicineDictionary.get(matches[0], [])
            
    # 3. If pediatric (age < 12), filter/modify for safety or preferred formulations
    if age is not None and int(age) < 12:
        ped_res = []
        for m in res:
            m_low = m.lower()
            if 'aspirin' in m_low or 'naproxen' in m_low:
                continue # Safety: Avoid these in children
            if 'paracetamol' in m_low:
                ped_res.append("Paracetamol Syrup")
            elif 'ibuprofen' in m_low:
                ped_res.append("Ibuprofen Suspension")
            elif 'cetirizine' in m_low:
                ped_res.append("Cetirizine Drops")
            else:
                ped_res.append(m)
        return ped_res if ped_res else ["Pediatric consult advised"]
        
    return res

load_data()

# --- Core Logic Functions ---

def ensemble_predict(symptoms_exp):
    input_vector = np.zeros(len(cols))
    for symptom in symptoms_exp:
        if symptom in cols:
            idx = list(cols).index(symptom)
            input_vector[idx] = 1
    svm_probs = model.predict_proba([input_vector])[0]
    dt_probs = clf.predict_proba([input_vector])[0]
    final_probs = (svm_probs + dt_probs) / 2
    top_indices = np.argsort(final_probs)[-3:][::-1]
    top_diseases = le.inverse_transform(top_indices)
    top_confidences = final_probs[top_indices]
    return list(zip(top_diseases, top_confidences))

def get_ayurvedic_remedies_for(name):
    """Return Ayurvedic remedy suggestions for a disease or symptom name.
    Uses fuzzy matching and synonym detection for better results.
    """
    if not name:
        return []
    n = str(name).strip().lower().replace(' ', '_')
    
    # 1. Direct lookup
    if n in ayurvedicRemedyDictionary:
        return ayurvedicRemedyDictionary[n]
    
    # 2. Fuzzy matching against keys
    matches = get_close_matches(n, list(ayurvedicRemedyDictionary.keys()), n=1, cutoff=0.7)
    if matches:
        return ayurvedicRemedyDictionary[matches[0]]
        
    # 3. Substring/Keyword search
    for key, remedies in ayurvedicRemedyDictionary.items():
        if key in n or n in key:
            return remedies
            
    # 4. Handle common synonyms/related terms
    synonyms = {
        'high_fever': 'fever', 'mild_fever': 'fever', 'shivering': 'fever',
        'head_ache': 'headache', 'migraine': 'headache',
        'runny_nose': 'common_cold', 'sneezing': 'common_cold',
        'stomach_pain': 'acidity', 'abdominal_pain': 'acidity', 'burning_micturition': 'acidity'
    }
    if n in synonyms:
        return ayurvedicRemedyDictionary.get(synonyms[n], [])
            
    return []

# --- Hospital Search Helper Functions ---

AMRITA_HOSPITALS_FALLBACK = [
    {'name': 'Amrita Hospital, Kochi', 'lat': 10.0336, 'lon': 76.3075, 'addr': 'Ponekkara, Kochi, Kerala'},
    {'name': 'Amrita Hospital, Faridabad', 'lat': 28.3845, 'lon': 77.3486, 'addr': 'Faridabad, Haryana'},
    {'name': 'Amrita Institute of Medical Sciences', 'lat': 10.0336, 'lon': 76.3075, 'addr': 'Kochi, Kerala'},
]

def _haversine_km(lat1, lon1, lat2, lon2):
    from math import radians, sin, cos, asin, sqrt
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    c = 2*asin(sqrt(a))
    return R*c

def geocode_location_OSM(q):
    if not q: return None
    try:
        headers = {
            'User-Agent': 'MediLinkHealthBot/1.3 (contact: support@medilink.example.com)',
            'Accept-Language': 'en-US,en;q=0.5'
        }
        # Try multiple geocoding services if needed, but Nominatim is usually enough if User-Agent is set
        url = 'https://nominatim.openstreetmap.org/search?' + urllib.parse.urlencode({
            'q': q, 
            'format': 'json', 
            'limit': 1,
            'addressdetails': 1
        })
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10, context=ssl_context) as response:
            data = response.read()
            js = json.loads(data)
            if js:
                lat = float(js[0]['lat'])
                lon = float(js[0]['lon'])
                disp = js[0].get('display_name','')
                return lat, lon, disp
    except Exception as e:
        print(f"Geocoding error for '{q}': {e}")
        # Fallback for common cities if API fails
        fallbacks = {
            'kochi': (10.0336, 76.3075, 'Kochi, Kerala, India'),
            'faridabad': (28.3845, 77.3486, 'Faridabad, Haryana, India'),
            'delhi': (28.6139, 77.2090, 'Delhi, India'),
            'mumbai': (19.0760, 72.8777, 'Mumbai, Maharashtra, India'),
            'bangalore': (12.9716, 77.5946, 'Bangalore, Karnataka, India'),
        }
        q_low = q.lower().strip()
        for city, coords in fallbacks.items():
            if city in q_low:
                return coords
    return None

def find_nearby_hospitals_logic(lat, lon, radius_km=50):
    """Searches for medical facilities with robust fallback and SSL handling."""
    items = []
    
    # Always include Amrita fallbacks if they are within the search radius (or as a primary suggestion)
    for h in AMRITA_HOSPITALS_FALLBACK:
        dist = _haversine_km(lat, lon, h['lat'], h['lon'])
        if dist <= radius_km:
            h_copy = h.copy()
            h_copy['distance_km'] = round(dist, 2)
            items.append(h_copy)

    try:
        query = (
            '[out:json][timeout:30];'
            '('
            'node["amenity"~"^(hospital|clinic|doctors|medical_center|health_post)$"](around:{radius},{lat},{lon});'
            'way["amenity"~"^(hospital|clinic|doctors|medical_center|health_post)$"](around:{radius},{lat},{lon});'
            'relation["amenity"~"^(hospital|clinic|doctors|medical_center|health_post)$"](around:{radius},{lat},{lon});'
            'node["healthcare"~"^(hospital|clinic|centre|doctor|health_post)$"](around:{radius},{lat},{lon});'
            'way["healthcare"~"^(hospital|clinic|centre|doctor|health_post)$"](around:{radius},{lat},{lon});'
            'relation["healthcare"~"^(hospital|clinic|centre|doctor|health_post)$"](around:{radius},{lat},{lon});'
            ');'
            'out center;'
        ).format(radius=int(radius_km*1000), lat=lat, lon=lon)

        endpoints = [
            'https://overpass-api.de/api/interpreter',
            'https://overpass.kumi.systems/api/interpreter',
            'https://lz4.overpass-api.de/api/interpreter'
        ]
        
        headers = {'User-Agent': 'MediLinkHealthBot/1.3 (contact: support@medilink.example.com)'}
        
        for ep in endpoints:
            try:
                req = urllib.request.Request(ep, data=query.encode('utf-8'), headers=headers)
                with urllib.request.urlopen(req, timeout=20, context=ssl_context) as response:
                    data = response.read()
                    js = json.loads(data)
                    if not js.get('elements'): continue
                    
                    for el in js.get('elements', []):
                        tags = el.get('tags', {})
                        name = tags.get('name') or tags.get('official_name') or tags.get('name:en') or "Medical Center"
                        hlat = el.get('lat') or el.get('center', {}).get('lat')
                        hlon = el.get('lon') or el.get('center', {}).get('lon')
                        if hlat and hlon:
                            dist = _haversine_km(lat, lon, hlat, hlon)
                            if dist <= radius_km:
                                items.append({
                                    'name': name,
                                    'lat': hlat,
                                    'lon': hlon,
                                    'distance_km': round(dist, 2),
                                    'addr': tags.get('addr:full') or f"{tags.get('addr:street', '')} {tags.get('addr:city', '')}".strip() or 'Address not available'
                                })
                    if items: break
            except Exception as e:
                print(f"Endpoint {ep} failed: {e}")
                continue
        
        # Deduplicate and sort
        unique_items = []
        seen = set()
        
        def balanced_priority(x):
            name_low = x['name'].lower()
            dist = x['distance_km']
            is_amrita = 'amrita' in name_low or 'amrt' in name_low
            if is_amrita: return (0, dist)
            if dist <= 10.0: return (1, dist)
            return (2, dist)
            
        items.sort(key=balanced_priority)
        for item in items:
            key = (item['name'].lower(), round(item['lat'], 4), round(item['lon'], 4))
            if key not in seen:
                seen.add(key)
                unique_items.append(item)
                
        return unique_items[:20]
    except Exception as e:
        print(f"Hospital logic error: {e}")
        return items # Return at least the fallbacks if API fails

# --- API Endpoints ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if data is None:
        return jsonify({'error': 'Invalid request'}), 400
    symptoms = data.get('symptoms', [])
    age = data.get('age')
    
    predictions = ensemble_predict(symptoms)
    results = []
    # Ensure prediction dictionary lookups are safe
    for disease, conf in predictions:
        # Normalize disease key for dict lookups
        disease_key = str(disease).strip()
        # Fetch data safely from dictionaries
        desc = description_list.get(disease_key, "No description available.")
        prec = precautionDictionary.get(disease_key) or []
        
        # Get medicines with age dose notes
        meds_raw = get_medicines_for(disease_key, age=age)
        meds_with_notes = []
        for m in meds_raw:
            note = age_dose_note(m.lower(), age)
            meds_with_notes.append(f"{m}{note}")

        results.append({
            'disease': disease_key.replace('_', ' ').title(),
            'confidence': float(conf),
            'description': desc,
            'precautions': prec,
            'specialty': DISEASE_SPECIALTY.get(disease_key, "General Physician"),
            'ayurvedic': get_ayurvedic_remedies_for(disease_key),
            'medicines': meds_with_notes
        })
    
    return jsonify({'results': results})

@app.route('/hospital_search', methods=['POST'])
def hospital_search():
    data = request.json
    if data is None:
        return jsonify({'status': 'error', 'message': 'Invalid request'}), 400
    
    lat = data.get('lat')
    lon = data.get('lon')
    q = data.get('location')
    
    if q and not (lat and lon):
        loc = geocode_location_OSM(q)
        if loc:
            lat, lon, _ = loc
        else:
            return jsonify({'status': 'error', 'message': 'Location not found'}), 404
            
    if lat and lon:
        hospitals = find_nearby_hospitals_logic(lat, lon)
        return jsonify({'status': 'success', 'hospitals': hospitals})
    
    return jsonify({'status': 'error', 'message': 'Coordinates or location name required'}), 400

@app.route('/symptoms', methods=['GET'])
def get_symptoms():
    return jsonify({'symptoms': list(cols)})

if __name__ == '__main__':
    app.run(debug=True, port=5001)
