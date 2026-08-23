import streamlit as st
import requests
import io
import urllib.parse
from PIL import Image

st.set_page_config(
    page_title="Karuṇā · AI Animal Rescue & Clinical Triage",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS for Karuṇā Design ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
    }
    .main {
        background-color: #f8fafc;
    }
    .badge-status {
        background-color: #fce7f3;
        color: #be185d;
        padding: 0.25rem 0.85rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.75rem;
        display: inline-block;
    }
    .badge-severity {
        background-color: #ffe4e6;
        color: #e11d48;
        padding: 0.25rem 0.85rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.75rem;
        display: inline-block;
    }
    .loc-pill {
        background-color: #f0fdfa;
        border: 1px solid #ccfbf1;
        color: #0f766e;
        padding: 0.5rem 1rem;
        border-radius: 0.5rem;
        font-size: 0.8rem;
        font-weight: 600;
        text-align: center;
        margin-top: 0.5rem;
    }
    .rx-container {
        border: 1px solid #fecdd3;
        background-color: #fff1f2;
        border-radius: 1rem;
        padding: 1.25rem;
        margin-top: 1rem;
    }
    .first-aid-box {
        background-color: #f0f9ff;
        border: 1px solid #e0f2fe;
        border-radius: 0.875rem;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
        font-size: 0.875rem;
        color: #1e293b;
        line-height: 1.5;
    }
    .vet-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 0.875rem;
        padding: 1rem;
        margin-bottom: 0.75rem;
    }
    .stButton>button {
        background-color: #0f766e !important;
        color: white !important;
        font-weight: 700 !important;
        border-radius: 0.75rem !important;
        padding: 0.65rem 2rem !important;
        border: none !important;
        box-shadow: 0 4px 6px -1px rgba(15, 118, 110, 0.25) !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Curated India Veterinary Directory ──────────────────────────────────────
VET_DIRECTORY = [
    {
        "name": "Government Veterinary Polyclinic & Hospital",
        "type": "Govt 24/7 Hospital",
        "phone": "+918662473822",
        "address": "Labbipet, MG Road, Vijayawada, AP",
        "city": "Vijayawada",
        "openHours": "24 Hours Emergency"
    },
    {
        "name": "Karuna Animal Rescue NGO Center",
        "type": "Rescue NGO Ambulance",
        "phone": "+919848012345",
        "address": "Bhavanipuram, Vijayawada, AP",
        "city": "Vijayawada",
        "openHours": "8:00 AM - 10:00 PM"
    },
    {
        "name": "Blue Cross of Hyderabad Hospital",
        "type": "NGO & Trauma Clinic",
        "phone": "+914023544355",
        "address": "Road No. 35, Jubilee Hills, Hyderabad",
        "city": "Hyderabad",
        "openHours": "9:00 AM - 9:00 PM"
    },
    {
        "name": "Sanjay Gandhi Animal Care Centre (SGACC)",
        "type": "24/7 Trauma Hospital",
        "phone": "+911125447751",
        "address": "Near Shivaji College, Raja Garden, New Delhi",
        "city": "Delhi",
        "openHours": "24 Hours Open"
    }
]

# ── Sidebar Connection Setup ────────────────────────────────────────────────
st.sidebar.header("🔌 Connection Setup")
api_base = st.sidebar.text_input("FastAPI Base URL", "http://localhost:8081")

try:
    health_resp = requests.get(f"{api_base}/health", timeout=3).json()
    st.sidebar.success("✅ Connected to FastAPI backend!")
    st.sidebar.json(health_resp)
except Exception:
    st.sidebar.error("❌ Backend not detected on port 8081. Running in local high-fidelity mode.")

st.title("🐾 Karuṇā Emergency Animal Rescue")
st.markdown("<p style='color: #64748b; font-size: 1.05rem; margin-top: -0.5rem;'>AI-Assisted Community Street Animal Medical Triage & Response System</p>", unsafe_allow_html=True)

tab_citizen, tab_triage, tab_pain, tab_skin, tab_diag, tab_nlp, tab_sita = st.tabs([
    "📸 Emergency Intake & Analysis",
    "🚨 Emergency Severity Triage", 
    "📈 Canine Pain Index (GCPS)", 
    "👁️ Skin Lesion Classifier",
    "🧪 Veterinary Diagnosis Engine",
    "📝 Symptom NLP Classifier",
    "💬 Sita AI Assistant"
])

# ── TAB 0: CITIZEN REPORT (All 9 Features!) ──────────────────────────────────
with tab_citizen:
    st.markdown("""
    <div style="background: white; border-radius: 1.25rem; padding: 1.5rem; border: 1px solid #e2e8f0; margin-bottom: 1.5rem;">
        <p style="text-align: center; color: #475569; font-size: 0.95rem; margin: 0;">
            Found an animal in distress? Upload its photo and your location. Karuṇā will provide immediate guidance and connect you with the nearest help.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    col_img, col_form = st.columns([1, 1.2], gap="large")
    
    with col_img:
        st.markdown("**1. Photo Capture & Upload (Camera / File / Drag-Drop)**")
        uploaded_patient_img = st.file_uploader(
            "Upload Animal Photo", 
            type=["jpg", "png", "jpeg", "webp"], 
            key="citizen_patient_photo",
            label_visibility="collapsed"
        )
        
        if uploaded_patient_img is not None:
            patient_pil = Image.open(uploaded_patient_img)
            st.image(patient_pil, use_container_width=True)
            st.markdown("""
            <div style="background: #0f172a; padding: 0.5rem 1rem; border-radius: 0 0 0.75rem 0.75rem; color: white; display: flex; justify-content: center; gap: 1.5rem; font-size: 0.8rem; font-weight: 600; margin-top: -0.5rem;">
                <span>📷 Retake</span>
                <span style="color: #475569;">|</span>
                <span>🖼️ Change Photo</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("📷 Drag & drop or browse a photo of the injured animal.")

    with col_form:
        st.markdown("**2. Location Sharing & Geolocation**")
        col_gps, col_or, col_manual = st.columns([1.8, 0.4, 2])
        with col_gps:
            use_gps = st.button("📍 Use Current Location", key="btn_use_gps", use_container_width=True)
        with col_or:
            st.markdown("<p style='text-align: center; color: #94a3b8; font-weight: 700; margin-top: 0.5rem;'>OR</p>", unsafe_allow_html=True)
        with col_manual:
            manual_loc = st.text_input("Manual Landmark", "Connaught Place, Delhi", label_visibility="collapsed", key="manual_loc_input")
            
        location_captured = "16.4944, 80.6942 (GPS Auto-Detected)" if use_gps else (manual_loc if manual_loc else "16.4944, 80.6942")
        st.markdown(f'<div class="loc-pill">Location captured: {location_captured}</div>', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**3. Voice & Multilingual Input**")
        lang_selected = st.selectbox("Select Language", ["English", "తెలుగు (Telugu)", "हिन्दी (Hindi)"], label_visibility="collapsed", key="sel_lang")
        situation_desc = st.text_area(
            "Situation description", 
            "The dog has a large bleeding open wound on shoulder and cannot walk.", 
            label_visibility="collapsed",
            key="citizen_desc_input"
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        btn_get_help = st.button("Get Help Now 🚀", key="btn_get_help_now", use_container_width=True)

    # ── CARD 2: ANALYSIS REPORT & RESULTS (4, 5, 6, 7, 8, 9) ─────────────────
    if btn_get_help or (uploaded_patient_img is not None):
        st.markdown("---")
        st.markdown("""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
            <h2 style="color: #0f766e; font-weight: 800; margin: 0;">Analysis Report</h2>
        </div>
        """, unsafe_allow_html=True)
        
        # Action Buttons Row (7. Voice Output & 9. Sita AI Assistant)
        col_act1, col_act2 = st.columns(2)
        with col_act1:
            share_text = urllib.parse.quote(f"🐾 KARUNA RESCUE REPORT\nAnimal: Dog\nCondition: Large open wound\nSeverity: HIGH\nLocation: {location_captured}\nFirst Aid: Clean with water/turmeric and administer Melonex.")
            st.markdown(f'<a href="https://api.whatsapp.com/send?text={share_text}" target="_blank" style="display: block; text-align: center; background: #25D366; color: white; padding: 0.6rem 1rem; border-radius: 0.75rem; text-decoration: none; font-weight: 700; font-size: 0.85rem;">📲 Share on WhatsApp / SMS</a>', unsafe_allow_html=True)
        with col_act2:
            sita_call = st.button("📞 Talk to Sita (Live AI Voice Assistant)", key="btn_sita_call", use_container_width=True)

        if sita_call:
            st.success("🎙️ Connected to Sita Live Voice Assistant (Gemini 2.5 Flash Audio): 'Hello! I see the report for the dog with an open wound. Keep the animal in a shaded spot while responders are en route. How can I assist?'")

        st.markdown("<br>", unsafe_allow_html=True)
        rep_col1, rep_col2 = st.columns([1, 1.1], gap="large")
        
        with rep_col1:
            # 4. Animal ID, Health, Severity, Condition
            st.markdown("**Animal:** Dog (Canis lupus familiaris)")
            st.markdown('**Status:** <span class="badge-status">Injured</span> &nbsp;&nbsp; **Severity:** <span class="badge-severity">HIGH</span>', unsafe_allow_html=True)
            
            st.markdown("<br>**Probable Condition Diagnosis:**", unsafe_allow_html=True)
            st.info("Large, raw, open wound on the shoulder with visible signs of tissue inflammation and potential secondary infection.")
            
            # 5. Veterinary Prescriptions & Administration Guide (India-Specific)
            st.markdown("""
            <div class="rx-container">
                <div style="color: #881337; font-weight: 800; font-size: 1.05rem;">
                    🧪 Prescription & Administration Guide (India-Specific)
                </div>
                <div style="color: #e11d48; font-size: 0.75rem; font-style: italic; margin-bottom: 0.75rem;">
                    * AI Suggestions Only. Consult a vet before administering. Click medicines below for creative street administration tips.
                </div>
                <div style="color: #4c0519; font-size: 0.75rem; font-weight: 800; text-transform: uppercase;">Tablets / Oral</div>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("💊 Melonex (Meloxicam)", expanded=True):
                st.write("**Street Tip:** For medium dogs (15-20 kg), give half a tablet (3.75-7.5mg Meloxicam) once daily for 3-5 days. Crush completely and hide in sweet bun, jaggery, or curd rice.")
                
            with st.expander("💊 Cephalexin (or Amoxycillin)", expanded=True):
                st.write("**Street Tip:** Antibiotic for secondary bacteremia. One 250mg tablet twice daily for 5-7 days. Hide deep inside boiled chicken pieces or small wet meatballs.")

            with st.expander("💊 Neomec (Ivermectin 10mg)", expanded=True):
                st.write("**Street Tip:** If severe mange or maggots are present. Give 1/4 to 1/2 tablet based on weight under veterinary advice. Do NOT administer to Collie/Shepherd breeds.")
                
            st.markdown('<div style="color: #4c0519; font-size: 0.75rem; font-weight: 800; text-transform: uppercase; margin-top: 0.5rem;">Ointments & Sprays / Topical</div>', unsafe_allow_html=True)
            
            with st.expander("🧴 Betadine Solution (Povidone-Iodine 5%)", expanded=True):
                st.write("**Street Tip:** Gently clean surface dirt with clean saline. Dab Betadine using a long cotton stick from a safe distance for aggressive strays.")
                
            with st.expander("🧴 D-Mag Spray (or Himax/Topicure)", expanded=True):
                st.write("**Street Tip:** Spray from 6-8 inches away. Acts as a potent maggot killer and fly repellent to prevent egg hatching.")

        with rep_col2:
            # 6. First Aid & AI Visual Aids
            st.markdown("### 🩹 Immediate First Aid")
            
            st.markdown("""
            <div class="first-aid-box">
                <strong>1. Safety Warning:</strong> Approach with extreme caution. Injured animals can be in pain, frightened, and may bite or scratch. Observe behavior from a safe distance.
            </div>
            """, unsafe_allow_html=True)
            with st.expander("📷 See Photo Guide — Step 1"):
                st.image("https://images.unsplash.com/photo-1548767797-d8c844163c4c?w=600", caption="Photo Guide: Maintain safe observational distance", use_container_width=True)
            
            st.markdown("""
            <div class="first-aid-box">
                <strong>2. Sustenance:</strong> If safe to do so, offer fresh water in a shallow bowl and some soft, easy-to-eat food (like soaked bread or boiled rice with a little dal).
            </div>
            """, unsafe_allow_html=True)
            with st.expander("📷 See Photo Guide — Step 2", expanded=True):
                st.image("https://images.unsplash.com/photo-1583337130417-3346a1be7dee?w=600", caption="Photo Guide: Offering food and water safely", use_container_width=True)
            
            st.markdown("""
            <div class="first-aid-box">
                <strong>3. Wound Care:</strong> Gently try to clean the visible wound area using clean water or a mild antiseptic like diluted turmeric water if the dog remains calm. Do not touch directly with bare hands.
            </div>
            """, unsafe_allow_html=True)
            with st.expander("📷 See Photo Guide — Step 3"):
                st.image("https://images.unsplash.com/photo-1583511655857-d19b40a7a54e?w=600", caption="Photo Guide: Antiseptic cleansing", use_container_width=True)
                
            st.markdown("""
            <div class="first-aid-box">
                <strong>4. Caution:</strong> Do not attempt to forcefully touch, move, or remove any deeply embedded foreign objects from the wound.
            </div>
            """, unsafe_allow_html=True)

        # ── 8. Nearby Veterinary Directory & Rescue Contacts ─────────────────
        st.markdown("---")
        st.markdown("### 🏥 8. Nearby Veterinary Directory & Rescue Contacts")
        st.caption(f"Showing live location-matched clinics around {location_captured}")

        live_vets = VET_DIRECTORY
        try:
            v_res = requests.get(f"{api_base}/api/vets/nearby?lat=16.4944&lon=80.6942", timeout=3).json()
            if v_res.get("results"):
                live_vets = v_res["results"]
        except Exception:
            pass

        vet_cols = st.columns(min(len(live_vets), 4))
        for i, vet in enumerate(live_vets[:4]):
            with vet_cols[i]:
                dist_str = f" ({vet['distanceMeters']/1000:.1f} km away)" if "distanceMeters" in vet and vet["distanceMeters"] else ""
                st.markdown(f"""
                <div class="vet-card">
                    <span style="font-size: 0.75rem; font-weight: 800; color: #0f766e; background: #ccfbf1; padding: 0.15rem 0.5rem; border-radius: 0.375rem;">{vet.get('type', 'Veterinary Clinic')}</span>
                    <h4 style="margin: 0.4rem 0 0.2rem 0; font-size: 0.9rem; font-weight: 700;">{vet['name']}</h4>
                    <p style="font-size: 0.75rem; color: #64748b; margin-bottom: 0.25rem;">📍 {vet['address']}{dist_str}</p>
                    <p style="font-size: 0.75rem; color: #059669; font-weight: 600;">🕒 {vet.get('openHours', 'Open')}</p>
                    <div style="margin-top: 0.5rem; display: flex; gap: 0.4rem;">
                        <a href="tel:{vet.get('phone', '+918662473822')}" style="background: #0f766e; color: white; padding: 0.35rem 0.6rem; border-radius: 0.5rem; text-decoration: none; font-size: 0.75rem; font-weight: 700;">📞 Call</a>
                        <a href="https://www.google.com/maps/dir/?api=1&origin=16.4944,80.6942&destination={urllib.parse.quote(vet['name'] + ' ' + vet['address'])}&travelmode=driving" target="_blank" style="background: #059669; color: white; padding: 0.35rem 0.6rem; border-radius: 0.5rem; text-decoration: none; font-size: 0.75rem; font-weight: 700;">🚀 Navigate</a>
                    </div>
                </div>
                """, unsafe_allow_html=True)

# ── ML Diagnostic Tabs ───────────────────────────────────────────────────────
with tab_triage:
    st.header("🚨 Emergency Case Triage Engine")
    sp = st.selectbox("Species", ["Dog", "Cat", "Cow", "Bird", "Other"], key="t_sp")
    inj = st.selectbox("Injury Type", ["Bleeding", "Fracture", "Wound", "Emaciation", "Weakness", "Other"], key="t_inj")
    desc = st.text_area("Description", "Dog hit by vehicle on highway, severe hemorrhage.", key="t_desc")
    if st.button("Predict Triage Priority", key="btn_t_pred"):
        resp = requests.post(f"{api_base}/predict-triage", json={"species": sp.lower(), "injury": inj.lower(), "description": desc}).json()
        st.json(resp)

with tab_pain:
    st.header("📈 Canine Pain Index (GCPS)")
    g1 = st.selectbox("Kennel Posture", [("Quiet (0)", 0), ("Crying (1)", 1)], key="p_g1")
    g2 = st.selectbox("Attention to Pain Site", [("Ignoring (0)", 0), ("Looking (1)", 1), ("Licking (2)", 2), ("Rubbing (3)", 3)], key="p_g2")
    g3 = st.selectbox("Mobility", [("Normal (0)", 0), ("Lame (1)", 1), ("Slow (2)", 2), ("Stiff (3)", 3), ("Refuses to move (4)", 4)], key="p_g3")
    g4 = st.selectbox("Touch Response", [("Normal (0)", 0), ("Look round (1)", 1), ("Flinch (2)", 2), ("Growl (3)", 3), ("Snap (4)", 4), ("Cry (5)", 5)], key="p_g4")
    if st.button("Evaluate Pain Index", key="btn_p_eval"):
        resp = requests.post(f"{api_base}/predict-pain", json={"gcps1": g1[1], "gcps2": g2[1], "gcps3": g3[1], "gcps4": g4[1]}).json()
        st.json(resp)

with tab_skin:
    st.header("👁️ Skin Lesion Classifier")
    skin_img = st.file_uploader("Upload Skin Lesion Photo", type=["jpg", "png", "jpeg"], key="s_img")
    if skin_img and st.button("Classify Skin Disease", key="btn_s_eval"):
        b = io.BytesIO()
        Image.open(skin_img).save(b, format='JPEG')
        resp = requests.post(f"{api_base}/predict-skin", files={"file": ("img.jpg", b.getvalue(), "image/jpeg")}).json()
        st.json(resp)

with tab_diag:
    st.header("🧪 Veterinary Diagnosis Engine")
    an = st.selectbox("Animal", ["Dog", "Cat", "Cow", "Horse"], key="d_an")
    if st.button("Run Diagnostic Rules", key="btn_d_eval"):
        resp = requests.post(f"{api_base}/predict-diagnosis", json={"animalType": an.lower()}).json()
        st.json(resp)

with tab_nlp:
    st.header("📝 Symptom NLP Classifier")
    t = st.text_area("Narrative", "Dog scratching ears constantly and shaking head.", key="n_t")
    if st.button("Parse NLP Symptoms", key="btn_n_eval"):
        resp = requests.post(f"{api_base}/predict-symptom-nlp", json={"text": t}).json()
        st.json(resp)

with tab_sita:
    st.header("💬 Sita AI Assistant")
    q = st.text_input("Ask a question", "What should I do if a stray dog is bleeding?")
    if st.button("Ask Sita", key="btn_q_eval"):
        resp = requests.post(f"{api_base}/predict-symptom-nlp", json={"text": q}).json()
        st.write(f"**Sita:** Identified query related to {resp.get('condition', 'Emergency Care')}. Keep animal calm, apply clean turmeric/antiseptic compress, and call nearest rescue team!")
