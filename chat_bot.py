import pandas as pd
from sklearn import preprocessing
from sklearn.tree import DecisionTreeClassifier
TREE_UNDEFINED = -2
import importlib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import csv
import warnings
from tkinter import *
from tkinter import font as tkfont
import re
from difflib import get_close_matches
import json
import urllib.parse
import urllib.request
import ssl
import os
import threading
import time

warnings.filterwarnings("ignore", category=DeprecationWarning)
RECOGNIZER_LANGUAGE = 'en-IN'

# --- Ultra-Modern UI Theme ---
THEME = {
    'primary': '#4f46e5',
    'primary_light': '#eef2ff',
    'sidebar_bg': '#111827',
    'chat_bg': '#f3f4f6',
    'bubble_user': '#4f46e5',
    'bubble_bot': '#ffffff',
    'text_user': '#ffffff',
    'text_bot': '#1f2937',
    'text_muted': '#6b7280',
    'accent': '#10b981',
    'white': '#ffffff',
    'border': '#e5e7eb'
}

HEALTH_TIPS = [
    "Stay hydrated! Aim for at least 8 glasses of water a day.",
    "A 30-minute walk can significantly improve your mood and health.",
    "Prioritize 7-8 hours of sleep for better mental clarity.",
    "Mindful eating helps in better digestion and weight management.",
    "Regular health check-ups can detect issues before they become serious."
]

def get_random_health_tip():
    import random
    return random.choice(HEALTH_TIPS)

try:
    ssl_context = ssl._create_unverified_context()
except:
    ssl_context = None

AMRITA_HOSPITALS_FALLBACK = [
    {'name': 'Amrita Hospital, Kochi', 'lat': 10.0336, 'lon': 76.3075, 'addr': 'Ponekkara, Kochi, Kerala'},
    {'name': 'Amrita Hospital, Faridabad', 'lat': 28.3845, 'lon': 77.3486, 'addr': 'Faridabad, Haryana'},
    {'name': 'Amrita Institute of Medical Sciences', 'lat': 10.0336, 'lon': 76.3075, 'addr': 'Kochi, Kerala'},
]

# --- ML & Data Setup ---
training = pd.read_csv('Training.csv')
testing = pd.read_csv('Testing.csv')
cols = training.columns[:-1]
le = preprocessing.LabelEncoder()
y = le.fit_transform(training['prognosis'])
clf = DecisionTreeClassifier().fit(training[cols], y)
model = SVC(probability=True).fit(training[cols], y)
reduced_data = training.groupby(training['prognosis']).max()

severityDictionary = {}
description_list = {}
precautionDictionary = {}

def load_data():
    try:
        with open('symptom_severity.csv') as f:
            reader = csv.reader(f); next(reader)
            for r in reader: severityDictionary[r[0]] = int(r[1])
        with open('symptom_Description.csv') as f:
            reader = csv.reader(f); next(reader)
            for r in reader: description_list[r[0]] = r[1]
        with open('symptom_precaution.csv') as f:
            reader = csv.reader(f); next(reader)
            for r in reader: precautionDictionary[r[0]] = [r[1], r[2], r[3], r[4]]
    except: pass
load_data()

# --- Helper Logic ---
def ensemble_predict(symptoms_exp):
    input_vector = np.zeros(len(cols))
    for symptom in symptoms_exp:
        if symptom in cols:
            idx = list(cols).index(symptom)
            input_vector[idx] = 1
    svm_probs = model.predict_proba([input_vector])[0]
    dt_probs = clf.predict_proba([input_vector])[0]
    final_probs = (svm_probs + dt_probs) / 2
    top_idx = np.argmax(final_probs)
    return le.inverse_transform([top_idx])[0]

def _haversine_km(lat1, lon1, lat2, lon2):
    from math import radians, sin, cos, asin, sqrt
    R = 6371.0
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    return R * 2 * asin(sqrt(a))

def ip_geolocate():
    # Try multiple geolocation services for robustness
    services = [
        ("https://ipapi.co/json/", lambda js: (float(js['latitude']), float(js['longitude']), f"{js.get('city', 'Unknown')}, {js.get('country_name', '')}")),
        ("http://ip-api.com/json/", lambda js: (float(js['lat']), float(js['lon']), f"{js.get('city', 'Unknown')}, {js.get('country', '')}")),
    ]
    
    for url, parser in services:
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'MediLinkBot/1.6 (Health AI)'})
            with urllib.request.urlopen(req, timeout=8, context=ssl_context) as response:
                js = json.loads(response.read())
                if js.get('status') == 'fail': continue
                return parser(js)
        except Exception as e:
            print(f"Geolocation service {url} failed: {e}")
            continue
    return None

def geocode_location(q):
    try:
        url = f'https://nominatim.openstreetmap.org/search?q={urllib.parse.quote(q)}&format=json&limit=1&accept-language=en'
        req = urllib.request.Request(url, headers={'User-Agent': 'MediLinkBot/1.6 (Health AI)'})
        with urllib.request.urlopen(req, timeout=10, context=ssl_context) as response:
            js = json.loads(response.read())
            if js:
                return float(js[0]['lat']), float(js[0]['lon']), js[0].get('display_name', q)
    except Exception as e:
        print(f"Nominatim geocode error: {e}")
    return None

def search_hospitals_coords(lat, lon, radius_km=20):
    items = []
    # Add fallbacks
    for h in AMRITA_HOSPITALS_FALLBACK:
        d = _haversine_km(lat, lon, h['lat'], h['lon'])
        if d <= radius_km or 'Amrita' in h['name']: # Always show Amrita hospitals if they are reasonably close or important
            items.append({'name': h['name'], 'distance_km': round(d, 2), 'addr': h.get('addr', 'Address N/A'), 'priority': True})

    try:
        q = (
            '[out:json][timeout:30];'
            '('
            'node["amenity"~"^(hospital|clinic|doctors|medical_center|health_post)$"](around:{r},{lat},{lon});'
            'way["amenity"~"^(hospital|clinic|doctors|medical_center|health_post)$"](around:{r},{lat},{lon});'
            'relation["amenity"~"^(hospital|clinic|doctors|medical_center|health_post)$"](around:{r},{lat},{lon});'
            'node["healthcare"~"^(hospital|clinic|centre|doctor|health_post)$"](around:{r},{lat},{lon});'
            'way["healthcare"~"^(hospital|clinic|centre|doctor|health_post)$"](around:{r},{lat},{lon});'
            'relation["healthcare"~"^(hospital|clinic|centre|doctor|health_post)$"](around:{r},{lat},{lon});'
            ');'
            'out center;'
        ).format(r=radius_km*1000, lat=lat, lon=lon)

        endpoints = [
            'https://overpass-api.de/api/interpreter',
            'https://overpass.kumi.systems/api/interpreter',
            'https://lz4.overpass-api.de/api/interpreter'
        ]
        
        data = None
        for ep in endpoints:
            try:
                req = urllib.request.Request(ep, data=q.encode('utf-8'), headers={'User-Agent': 'MediLinkBot/1.6'})
                with urllib.request.urlopen(req, timeout=20, context=ssl_context) as response:
                    data = json.loads(response.read())
                    if data and data.get('elements'):
                        break
            except Exception as e:
                print(f"Endpoint {ep} failed: {e}")
                continue
        
        if data and data.get('elements'):
            for el in data.get('elements', []):
                tags = el.get('tags', {})
                name = tags.get('name') or tags.get('official_name') or tags.get('name:en') or "Medical Facility"
                hlat = el.get('lat') or el.get('center', {}).get('lat')
                hlon = el.get('lon') or el.get('center', {}).get('lon')
                if hlat and hlon:
                    dist = _haversine_km(lat, lon, hlat, hlon)
                    items.append({
                        'name': name,
                        'distance_km': round(dist, 2),
                        'addr': tags.get('addr:full') or f"{tags.get('addr:street', '')} {tags.get('addr:city', '')}".strip() or 'Address N/A',
                        'priority': 'amrita' in name.lower() or 'amrt' in name.lower()
                    })

        # Deduplicate and sort
        seen = set()
        unique = []
        for it in items:
            key = it['name'].lower()
            if key not in seen:
                seen.add(key)
                unique.append(it)

        unique.sort(key=lambda x: (not x.get('priority', False), x['distance_km']))
        return unique[:20]
    except Exception as e:
        print(f"Hospital search error: {e}")
        return items

from tkinter import messagebox, ttk

def open_booking_popup(hospital_name="City General Hospital"):
    # Create the pop-up window
    top = Toplevel(root)
    top.title("Book Appointment")
    top.geometry("400x550")
    top.configure(bg="#F9FAFB")
    top.resizable(False, False)

    # Header Card
    header = Frame(top, bg="#4f46e5", height=80)
    header.pack(fill=X)
    Label(header, text="Confirm Appointment", font=("Inter", 14, "bold"), 
          bg="#4f46e5", fg="white").pack(pady=20)

    # Content Container
    card = Frame(top, bg="white", padx=20, pady=20, highlightthickness=1, highlightbackground="#E5E7EB")
    card.place(relx=0.5, rely=0.55, width=340, height=380, anchor=CENTER)

    # Hospital Name Label
    Label(card, text=f"Hospital: {hospital_name}", font=("Inter", 10, "bold"), 
          bg="white", fg="#111827", wraplength=300).pack(anchor=W, pady=(0, 15))

    # Form Fields
    def create_field(parent, label_text):
        Label(parent, text=label_text, font=("Inter", 9), bg="white", fg="#4B5563").pack(anchor=W)
        entry = Entry(parent, font=("Inter", 10), bg="#F3F4F6", relief=FLAT)
        entry.pack(fill=X, pady=(2, 10), ipady=5)
        return entry

    name_entry = create_field(card, "Full Name")
    phone_entry = create_field(card, "Phone Number")

    # Time Slot Dropdown
    Label(card, text="Preferred Time Slot", font=("Inter", 9), bg="white", fg="#4B5563").pack(anchor=W)
    slots = ["09:00 AM", "10:30 AM", "01:00 PM", "03:30 PM", "05:00 PM"]
    slot_cb = ttk.Combobox(card, values=slots, state="readonly", font=("Inter", 10))
    slot_cb.set("Select a slot")
    slot_cb.pack(fill=X, pady=(2, 20))

    def submit_booking():
        if not name_entry.get() or not phone_entry.get() or slot_cb.get() == "Select a slot":
            messagebox.showwarning("Incomplete", "Please fill all fields to book.")
            return
        messagebox.showinfo("Success", f"Appointment confirmed for {name_entry.get()}\n"
                                     f"Hospital: {hospital_name}\n"
                                     f"Time: {slot_cb.get()}\n"
                                     f"Token ID: AMRT-{int(time.time()) % 10000}")
        top.destroy()

    Button(card, text="Confirm Booking", command=submit_booking,
                 bg="#4f46e5", fg="white", font=("Inter", 10, "bold"),
                 activebackground="#4338ca", relief=FLAT, cursor="hand2").pack(fill=X, pady=10, ipady=8)

def add_hospital_bubble(h):
    ChatLog.config(state=NORMAL)
    tag_name = f"hosp_{time.time()}_{h['name'][:5]}"
    
    bg = THEME['bubble_bot']
    fg = THEME['text_bot']
    
    bubble_frame = Frame(ChatLog, bg=bg, padx=15, pady=10, highlightthickness=1, highlightbackground=THEME['border'])
    
    header_frame = Frame(bubble_frame, bg=bg)
    header_frame.pack(fill=X)
    
    tag = "🌟 [AMRT]" if h.get('priority') else "🏥"
    Label(header_frame, text=f"{tag} {h['name']}", font=("Inter", 11, "bold"), bg=bg, fg=fg, justify=LEFT).pack(side=LEFT)
    Label(header_frame, text=f"{h['distance_km']} km", font=("Inter", 9), bg=bg, fg=THEME['text_muted']).pack(side=RIGHT)
    
    if h.get('addr'):
        Label(bubble_frame, text=h['addr'], font=("Inter", 9), bg=bg, fg=THEME['text_muted'], wraplength=350, justify=LEFT).pack(anchor=W, pady=2)
    
    btn_frame = Frame(bubble_frame, bg=bg)
    btn_frame.pack(fill=X, pady=(10, 0))
    
    def open_maps(name=h['name'], addr=h.get('addr', '')):
        import webbrowser
        q = urllib.parse.quote(f"{name} {addr}")
        webbrowser.open(f"https://www.google.com/maps/search/?api=1&query={q}")

    Button(btn_frame, text="📍 Directions", font=("Inter", 8, "bold"), bg=THEME['primary_light'], fg=THEME['primary'], 
           bd=0, padx=10, pady=5, command=open_maps, cursor="hand2").pack(side=LEFT, padx=(0, 10))
    
    Button(btn_frame, text="📅 Book Appointment", font=("Inter", 8, "bold"), bg=THEME['accent'], fg="white", 
           bd=0, padx=10, pady=5, command=lambda: open_booking_popup(h['name']), cursor="hand2").pack(side=LEFT)
    
    ChatLog.window_create(END, window=bubble_frame)
    ChatLog.insert(END, "\n")
    ChatLog.see(END)
    ChatLog.config(state=DISABLED)

def manual_search_hospital(location_query):
    add_bubble(f"🔍 Searching for hospitals near '{location_query}'...", "Bot")
    def _task():
        loc = geocode_location(location_query)
        if not loc:
            root.after(0, lambda: add_bubble(
                f"❌ Could not find location '{location_query}'. Please try another area name.",
                "Bot"))
            return
        lat, lon, disp = loc
        hospitals = search_hospitals_coords(lat, lon)
        def _update():
            if not hospitals:
                add_bubble(f"😕 No hospitals found within 20km of {disp}. Try a different location.", "Bot")
            else:
                add_bubble(f"🏥 Nearby AMRT Assistance Facilities near {disp}:", "Bot")
                for h in hospitals:
                    add_hospital_bubble(h)
                add_bubble("💡 Tip: For emergencies, always call your local emergency number!", "Bot")
        root.after(0, _update)
    threading.Thread(target=_task, daemon=True).start()

def start_hospital_assistance():
    add_bubble("📡 Detecting your location for AMRT facility search...", "Bot")

    def _task():
        loc = ip_geolocate()
        if not loc:
            root.after(0, lambda: add_bubble(
                "📍 Location access denied or unavailable.\n\nPlease type your city or area name (e.g., 'Kochi' or 'Faridabad') in the chat to search for nearby hospitals manually.",
                "Bot"))
            return

        lat, lon, disp = loc
        root.after(0, lambda: add_bubble(f"📡 Location detected: {disp}. Searching within 20km radius...", "Bot"))

        hospitals = search_hospitals_coords(lat, lon)

        def _update_ui():
            if not hospitals:
                add_bubble(
                    f"😕 No hospitals found within 20km of {disp}.\n\nTry typing your city name in the chat for a manual search.",
                    "Bot")
            else:
                add_bubble(f"✅ Found {len(hospitals)} Nearby AMRT Assistance Facilities:", "Bot")
                for h in hospitals:
                    add_hospital_bubble(h)
                add_bubble("💡 Tip: For emergencies, always call your local emergency number!", "Bot")
        root.after(0, _update_ui)

    threading.Thread(target=_task, daemon=True).start()

def recurse_flow():
    global flag_endloop, node, depth, ans
    while True:
        if not str(ans or "").strip().isdigit(): yield "Enter symptom duration (days)."
        else:
            num_days = int(str(ans).strip())
            disease = le.inverse_transform(clf.tree_.value[0][0].nonzero()[0])[0]
            syms = list(reduced_data.columns[reduced_data.loc[disease].values[0].nonzero()])
            add_bubble(f"Checking: {', '.join(syms)}", "Bot")
            yield "Reply with yes/no for each."
            confirmed = [s for s, t in zip(syms, (ans or "").lower().split(',')) if 'y' in t]
            res = ensemble_predict(confirmed)
            add_bubble(f"Primary Diagnosis: {res.title()}", "Bot")
            add_bubble(description_list.get(res, "No info."), "Bot")
            yield "Start over? (yes/no)"

def start_flow():
    global ans
    yield "Hi! I'm MediLink AI. What's your name?"
    name = ans
    while True:
        yield f"Hi {name}! How old are you?"
        if (ans or "").isdigit(): break
    while True:
        yield "Describe your primary symptom (e.g. fever)."
        m = get_close_matches((ans or "").lower(), [c.lower() for c in cols], n=1)
        if m: globals()['disease_input'] = m[0]; break
        else: yield "Try another symptom name."
    global flag_endloop; flag_endloop = True
    yield "From how many days?"

# --- Conversation Engine ---
ans = None
flag_endloop = False
tree_init = start_flow()
tree_main = recurse_flow()

# --- UI Engine ---
def add_bubble(text, sender):
    ChatLog.config(state=NORMAL)
    is_user = (sender == "You")
    tag_name = f"msg_{time.time()}"
    ChatLog.tag_configure(tag_name, justify='right' if is_user else 'left')
    bg = THEME['bubble_user'] if is_user else THEME['bubble_bot']
    fg = THEME['text_user'] if is_user else THEME['text_bot']
    bubble_frame = Frame(ChatLog, bg=bg, padx=15, pady=10, highlightthickness=1, highlightbackground=THEME['border'])
    Label(bubble_frame, text=text, font=("Inter", 11), bg=bg, fg=fg, wraplength=400, justify=LEFT).pack()
    ChatLog.window_create(END, window=bubble_frame)
    ChatLog.tag_add(tag_name, "end-2c", "end-1c")
    ChatLog.insert(END, "\n")
    ChatLog.see(END)
    ChatLog.config(state=DISABLED)

def handle_send(event=None):
    msg = EntryBox.get("1.0", 'end-1c').strip()
    EntryBox.delete("1.0", END)
    if not msg: return

    global ans, tree_init, tree_main, flag_endloop
    add_bubble(msg, "You")
    ans = msg

    # Check for manual hospital search trigger
    hospital_keywords = ['hospital', 'hospitals', 'amrt', 'medical facility', 'clinic', 'doctor']
    if any(keyword in msg.lower() for keyword in hospital_keywords):
        city_match = re.search(r'(?:in|near)\s+([a-zA-Z\s]+)', msg, re.IGNORECASE)
        if city_match:
            city_name = city_match.group(1).strip()
            manual_search_hospital(city_name)
            return
        else:
            # If hospital keyword is present but no city, or just a city name, try to geocode the message itself
            # This handles cases like "Kochi hospitals" or just "Kochi"
            manual_search_hospital(msg)
            return

    try:
        res = tree_main.__next__() if flag_endloop else tree_init.__next__()
        add_bubble(res, "Bot")
    except StopIteration:
        tree_init, tree_main, flag_endloop = start_flow(), recurse_flow(), False
        add_bubble(tree_init.__next__(), "Bot")

# --- Application Entry ---
root = Tk()
root.title("MediLink AI | Smart Health Hub")
root.geometry("1000x750")
root.configure(bg=THEME['chat_bg'])

Sidebar = Frame(root, bg=THEME['sidebar_bg'], width=280); Sidebar.pack(side=LEFT, fill=Y); Sidebar.pack_propagate(False)
Label(Sidebar, text="🏥", font=("Inter", 48), bg=THEME['sidebar_bg']).pack(pady=(50, 10))
Label(Sidebar, text="MediLink AI", font=("Inter", 20, "bold"), bg=THEME['sidebar_bg'], fg="white").pack()
Label(Sidebar, text="PRO HEALTH SUITE", font=("Inter", 8, "bold"), bg=THEME['sidebar_bg'], fg=THEME['text_muted']).pack(pady=(0, 40))

def nav_btn(txt, icon, cmd):
    f = Frame(Sidebar, bg=THEME['sidebar_bg'], cursor="hand2", pady=15, padx=25); f.pack(fill=X)
    Label(f, text=icon, font=("Inter", 14), bg=THEME['sidebar_bg'], fg=THEME['text_muted']).pack(side=LEFT)
    Label(f, text=txt, font=("Inter", 11, "bold"), bg=THEME['sidebar_bg'], fg=THEME['text_muted']).pack(side=LEFT, padx=15)
    f.bind("<Button-1>", lambda e: cmd())

nav_btn("Smart Health", "💬", lambda: add_bubble("Bot reset. How can I help today?", "Bot"))
nav_btn("AMRT Assistance", "📍", start_hospital_assistance)

TipF = Frame(Sidebar, bg='#1e293b', padx=20, pady=25); TipF.pack(side=BOTTOM, fill=X, padx=20, pady=40)
TipL = Label(TipF, text=get_random_health_tip(), font=("Inter", 10), bg='#1e293b', fg='#94a3b8', wraplength=200, justify=LEFT); TipL.pack()
def rotate(): TipL.config(text=get_random_health_tip()); root.after(10000, rotate)
rotate()

Main = Frame(root, bg=THEME['chat_bg']); Main.pack(side=LEFT, fill=BOTH, expand=True)
Head = Frame(Main, bg=THEME['white'], height=80, bd=0, highlightthickness=1, highlightbackground=THEME['border']); Head.pack(fill=X); Head.pack_propagate(False)
Label(Head, text="AI Health Assistant", font=("Inter", 14, "bold"), bg=THEME['white'], fg=THEME['sidebar_bg'], padx=40).pack(side=LEFT, fill=Y)
Label(Head, text="● ONLINE", font=("Inter", 9, "bold"), bg=THEME['white'], fg=THEME['accent'], padx=40).pack(side=RIGHT, fill=Y)

ChatContainer = Frame(Main, bg=THEME['chat_bg']); ChatContainer.pack(fill=BOTH, expand=True)
ChatLog = Text(ChatContainer, bd=0, bg=THEME['chat_bg'], font=("Inter", 11), padx=40, pady=40, state=DISABLED)
ChatLog.pack(side=LEFT, fill=BOTH, expand=True)
scrollbar = Scrollbar(ChatContainer, command=ChatLog.yview, orient=VERTICAL); ChatLog['yscrollcommand'] = scrollbar.set; scrollbar.pack(side=RIGHT, fill=Y)
def _on_mousewheel(event): ChatLog.yview_scroll(int(-1*(event.delta/120)), "units")
ChatLog.bind("<MouseWheel>", _on_mousewheel)

Dock = Frame(Main, bg=THEME['white'], height=120, bd=0, highlightthickness=1, highlightbackground=THEME['border']); Dock.pack(fill=X, side=BOTTOM); Dock.pack_propagate(False)
Pill = Frame(Dock, bg=THEME['chat_bg'], padx=2, pady=2); Pill.place(x=40, y=25, height=70, width=650)
EntryBox = Text(Pill, bd=0, bg=THEME['chat_bg'], font=("Inter", 11), padx=20, pady=20); EntryBox.pack(fill=BOTH, expand=True)
EntryBox.bind("<Return>", lambda e: [handle_send(), "break"][1])
Button(Dock, text="✈️", font=("Inter", 20), bg=THEME['primary'], fg="white", bd=0, command=handle_send, width=4).place(x=710, y=25, height=70)
Button(Dock, text="🎤", font=("Inter", 20), bg="#6b7280", fg="white", bd=0, width=4).place(x=810, y=25, height=70)

tree_init, tree_main = start_flow(), recurse_flow()
add_bubble(tree_init.__next__(), "Bot")

root.mainloop()
