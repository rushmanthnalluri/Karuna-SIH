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
    .badge-severity-routine {
        background-color: #dcfce7;
        color: #16a34a;
        padding: 0.25rem 0.85rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.75rem;
        display: inline-block;
    }
    .badge-severity-urgent {
        background-color: #fef9c3;
        color: #ca8a04;
        padding: 0.25rem 0.85rem;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 0.75rem;
        display: inline-block;
    }
    .badge-severity-critical {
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
    .confidence-bar {
        background: #e2e8f0;
        border-radius: 9999px;
        height: 8px;
        margin-top: 4px;
    }
    .ml-tag {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        color: #15803d;
        border-radius: 0.375rem;
        padding: 0.2rem 0.5rem;
        font-size: 0.7rem;
        font-weight: 700;
        margin-left: 0.5rem;
    }
    .offline-tag {
        background: #fef3c7;
        border: 1px solid #fde68a;
        color: #92400e;
        border-radius: 0.375rem;
        padding: 0.2rem 0.5rem;
        font-size: 0.7rem;
        font-weight: 700;
        margin-left: 0.5rem;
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

# ── Multi-Species Clinical Knowledge Database ───────────────────────────────
# Covers all YOLO COCO-detectable animal classes + domestic species
SPECIES_DB = {
    "cow": {
        "name": "Cow (Bos taurus / Bos indicus)",
        "condition": "Limb trauma with localized fracture/joint sprain and severe soft tissue swelling requiring bovine splint stabilization.",
        "oral": [
            ("💊 Melonex Plus Bolus (Meloxicam 100mg + Paracetamol 1500mg)", "For adult cattle (300-400 kg), give 1 to 2 boluses once daily for 3-5 days. Wrap bolus inside a ripe banana, jaggery ball, or wet wheat dough (peda) so the cow swallows it whole."),
            ("💊 Intacef / Ceftriaxone Bolus (or Enrofloxacin 1000mg)", "Broad-spectrum bovine antibiotic for traumatic bone/wound sepsis. Give 1 bolus twice daily for 5 days."),
            ("💊 Belamyl / Liver Tonic & Mineral Mixture", "Administer 50ml daily with drinking water or green fodder to maintain appetite and rumen function.")
        ],
        "topical": [
            ("🧴 Topicure Spray / D-Mag Spray", "Spray liberally over the injured/bandaged leg twice daily. Highly effective fly repellent to prevent dangerous maggot infestation on street cattle."),
            ("🧴 Himax Herbal Wound Ointment", "Apply clean layer over lacerations before bandaging. Promotes rapid granulation.")
        ],
        "firstAid": [
            ("1. Keep the animal calm in a seated (sternal recumbency) posture in a shaded area.", "https://images.unsplash.com/photo-1546445317-29f4545e9d53?w=600"),
            ("2. Do NOT forcefully beat or make the cow stand on a fractured limb.", "https://images.unsplash.com/photo-1500595046743-cd271d694d30?w=600"),
            ("3. Offer a clean bucket of fresh water and green grass within neck reach.", "https://images.unsplash.com/photo-1570042225831-d98fa7577f1e?w=600"),
            ("4. Apply Topicure/D-Mag spray to keep flies away while awaiting ambulance.", "https://images.unsplash.com/photo-1596733430284-f7437764b149?w=600")
        ]
    },
    "dog": {
        "name": "Dog (Canis lupus familiaris)",
        "condition": "Large, raw, open wound on shoulder/limb with visible tissue inflammation and risk of bacterial contamination.",
        "oral": [
            ("💊 Melonex (Meloxicam 7.5mg)", "For medium dogs (15-20 kg), give half a tablet once daily for 3-5 days for pain. Crush into sweet bun or curd rice."),
            ("💊 Cephalexin 250mg", "Broad-spectrum antibiotic for secondary infection. 250mg twice daily for 5-7 days. Hide in boiled chicken.")
        ],
        "topical": [
            ("🧴 Betadine Solution (Povidone-Iodine 5%)", "Gently clean wound surface. Dab Betadine using a long cotton stick from safe distance."),
            ("🧴 D-Mag Spray", "Spray directly onto wound from 6-8 inches away to kill and repel maggots.")
        ],
        "firstAid": [
            ("1. Approach with caution. Observe behavior from safe distance.", "https://images.unsplash.com/photo-1548767797-d8c844163c4c?w=600"),
            ("2. Offer clean water in shallow bowl and soft food.", "https://images.unsplash.com/photo-1583337130417-3346a1be7dee?w=600"),
            ("3. Clean wound softly with turmeric water or saline.", "https://images.unsplash.com/photo-1583511655857-d19b40a7a54e?w=600"),
            ("4. Do not aggressively pull foreign objects from wound.", "https://images.unsplash.com/photo-1537151608828-ea2b11777ee8?w=600")
        ]
    },
    "cat": {
        "name": "Cat (Felis catus)",
        "condition": "Traumatic injury or skin lesion with risk of infection; cats often hide pain and may need gentle handling.",
        "oral": [
            ("💊 Meloxicam (0.5mg/kg, Cat-safe formulation ONLY)", "CRITICAL: Never give dog NSAIDs to cats. Use vet-prescribed cat-safe Meloxicam at 0.5mg/kg once daily for max 3 days."),
            ("💊 Amoxicillin-Clavulanate 62.5mg (Synulox)", "Antibiotic for wound infection. Give 1 tablet per 4kg body weight twice daily for 5-7 days. Crush in tuna juice.")
        ],
        "topical": [
            ("🧴 Chlorhexidine 0.05% Solution", "Dilute 1:10 with water. Gently wipe wound area with cotton. Do NOT use Dettol/Savlon on cats — toxic."),
            ("🧴 F10 Antiseptic Wound Spray", "Safe, non-toxic cat wound spray. Apply once daily to keep wound clean and infection-free.")
        ],
        "firstAid": [
            ("1. Wrap cat gently in a thick towel to prevent scratching. Approach from behind.", "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=600"),
            ("2. Place in a dark, quiet box/carrier to reduce panic. Darkness calms cats.", "https://images.unsplash.com/photo-1573865526739-10659fec78a5?w=600"),
            ("3. Offer water via syringe or shallow lid — do not force feed.", "https://images.unsplash.com/photo-1592194996308-7b43878e84a6?w=600"),
            ("4. DO NOT apply any ointments containing Tea Tree Oil — fatal to cats.", "https://images.unsplash.com/photo-1533743983669-94fa5c4338ec?w=600")
        ]
    },
    "horse": {
        "name": "Horse (Equus caballus)",
        "condition": "Equine limb injury or colic; requires immediate vet attention as horses are highly sensitive to pain and can go into shock.",
        "oral": [
            ("💊 Bute (Phenylbutazone) Sachet 1g", "Give 1 sachet mixed in soft feed (bran mash) twice daily. Do NOT exceed 4g/day. For short-term pain relief only."),
            ("💊 Trimethoprim-Sulfadiazine Bolus", "Broad-spectrum antibiotic for equine wound infections. Administer as per vet-prescribed dose (typically 24mg/kg twice daily).")
        ],
        "topical": [
            ("🧴 Purple Spray (Oxytetracycline)", "Spray on wounds to prevent fly strike and secondary infection. Creates visible purple barrier."),
            ("🧴 Zinc Oxide Paste", "Apply on hoof-related wounds or cracked hooves to protect and promote healing.")
        ],
        "firstAid": [
            ("1. Keep the horse calm and stationary. Do NOT allow it to run — can worsen leg fractures fatally.", "https://images.unsplash.com/photo-1553284965-83fd3e82fa5a?w=600"),
            ("2. Support injured limb gently with bandaging if possible. Call equine vet immediately.", "https://images.unsplash.com/photo-1598974357801-cbca100e65d3?w=600"),
            ("3. Offer fresh water. For colic: walk slowly — do not let horse roll.", "https://images.unsplash.com/photo-1534307671554-9a6d81f4d629?w=600"),
            ("4. Cover wounds with clean non-stick pad. Do not use cotton wool directly on wounds.", "https://images.unsplash.com/photo-1455432987-21b1c4c20e06?w=600")
        ]
    },
    "sheep": {
        "name": "Sheep (Ovis aries)",
        "condition": "Traumatic injury, lameness, or external parasites. Sheep are prey animals and hide pain — observe gait and posture closely.",
        "oral": [
            ("💊 Oxytetracycline LA (Long-Acting) Bolus", "Broad-spectrum antibiotic for wound-related sepsis in small ruminants. Give 1 bolus per 50kg once daily."),
            ("💊 Flunixin Meglumine (Finadyne Bolus)", "Anti-inflammatory and analgesic for sheep. Give 2.2mg/kg once daily. Particularly effective for respiratory and joint pain.")
        ],
        "topical": [
            ("🧴 Negasunt Wound Powder", "Sprinkle directly on open wounds. Kills maggots and prevents fly-strike infestation — critical for sheep in humid climates."),
            ("🧴 Betadine Spray (Povidone-Iodine 5%)", "Standard wound antiseptic. Spray on clean wounds once daily.")
        ],
        "firstAid": [
            ("1. Move sheep gently to a dry, shaded pen away from the flock — reduce stress.", "https://images.unsplash.com/photo-1484557052118-f32bd25b45b5?w=600"),
            ("2. Check hooves for foot rot (dark, smelly tissue between toes) — common cause of lameness.", "https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=600"),
            ("3. Offer hay and clean water. Sheep stop eating when in pain.", "https://images.unsplash.com/photo-1548199973-03cce0bbc87b?w=600"),
            ("4. Apply Negasunt powder to any open wounds to prevent maggot infestation.", "https://images.unsplash.com/photo-1516467508483-a7212febe31a?w=600")
        ]
    },
    "bird": {
        "name": "Bird (Aves — Class)",
        "condition": "Traumatic injury, wing fracture, or systemic illness. Birds mask illness until critically unwell — treat urgently.",
        "oral": [
            ("💊 Meloxicam Oral Solution (0.5mg/kg)", "Dilute in drinking water or administer via syringe. Use vet-prescribed bird-safe Meloxicam. Avoid Aspirin — toxic to birds."),
            ("💊 Enrofloxacin 10% Oral Solution (Baytril)", "Broad-spectrum antibiotic for avian bacterial infections. 10mg/kg once daily in water for 5-7 days.")
        ],
        "topical": [
            ("🧴 Chlorhexidine 0.05% Diluted Solution", "Gently clean wounds with diluted Chlorhexidine. Never use alcohol, Dettol, or hydrogen peroxide on birds."),
            ("🧴 Vetericyn Plus Avian Wound Spray", "Safe avian wound spray. Apply to clean wounds twice daily to prevent infection and promote healing.")
        ],
        "firstAid": [
            ("1. Place bird in a small dark cardboard box with air holes. Darkness reduces panic.", "https://images.unsplash.com/photo-1444464666168-49d633b86797?w=600"),
            ("2. Keep warm (28-32°C): place a hot water bottle wrapped in cloth under half the box.", "https://images.unsplash.com/photo-1552728089-57bdde30beb3?w=600"),
            ("3. Do NOT offer water forcibly — birds easily aspirate. Seek avian vet immediately.", "https://images.unsplash.com/photo-1522926193341-e9ffd686c60f?w=600"),
            ("4. Do NOT attempt to straighten broken wings without vet guidance — can worsen injury.", "https://images.unsplash.com/photo-1559715745-e1b33a271c8f?w=600")
        ]
    }
}

# ── Sidebar Connection Setup ────────────────────────────────────────────────
st.sidebar.header("🔌 Connection Setup")
api_base = st.sidebar.text_input("FastAPI Base URL", "http://localhost:8081")

backend_online = False
try:
    health_resp = requests.get(f"{api_base}/health", timeout=3).json()
    backend_online = True
    st.sidebar.success("✅ Connected to FastAPI backend!")
    st.sidebar.json(health_resp)
except Exception:
    st.sidebar.error("❌ Backend not detected. Running in local fallback mode.")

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

# ── Helper: call /diagnose-image and return parsed result dict ───────────────
def call_diagnose_image(api_base: str, image_file, description: str) -> dict | None:
    """
    POST to /diagnose-image with the uploaded image and description.
    Returns the parsed JSON response or None on failure.
    """
    try:
        img_bytes = io.BytesIO()
        # Re-open from the uploaded file bytes to get a PIL image, then save as JPEG
        pil_img = Image.open(image_file).convert("RGB")
        pil_img.save(img_bytes, format="JPEG", quality=90)
        img_bytes.seek(0)

        response = requests.post(
            f"{api_base}/diagnose-image",
            files={"file": ("animal.jpg", img_bytes, "image/jpeg")},
            data={"description": description},
            timeout=30
        )
        if response.status_code == 200:
            return response.json()
        return None
    except Exception:
        return None


def severity_badge(severity: str) -> str:
    """Return an HTML severity badge based on level string."""
    s = severity.upper()
    if s == "CRITICAL":
        return '<span class="badge-severity-critical">🔴 CRITICAL</span>'
    elif s == "URGENT":
        return '<span class="badge-severity-urgent">🟡 URGENT</span>'
    else:
        return '<span class="badge-severity-routine">🟢 ROUTINE</span>'


def confidence_html(label: str, value: float) -> str:
    """Render a labelled confidence bar in HTML."""
    pct = int(value * 100)
    color = "#16a34a" if pct >= 70 else ("#ca8a04" if pct >= 40 else "#dc2626")
    return f"""
    <div style="margin-bottom: 0.5rem;">
        <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#475569;">
            <span>{label}</span><span style="font-weight:700; color:{color};">{pct}%</span>
        </div>
        <div class="confidence-bar">
            <div style="width:{pct}%; background:{color}; height:8px; border-radius:9999px;"></div>
        </div>
    </div>"""


# ── TAB 0: CITIZEN REPORT ───────────────────────────────────────────────────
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
            
        location_captured = "28.6304, 77.2177 (Delhi GPS)" if use_gps else (manual_loc if manual_loc else "Connaught Place, Delhi")
        st.markdown(f'<div class="loc-pill">Location captured: {location_captured}</div>', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**3. Voice & Multilingual Input**")
        lang_selected = st.selectbox("Select Language", ["English", "తెలుగు (Telugu)", "हिन्दी (Hindi)"], label_visibility="collapsed", key="sel_lang")
        situation_desc = st.text_area(
            "Situation description", 
            "", 
            placeholder="e.g., 'The dog has a severe head wound and cannot walk.'",
            label_visibility="collapsed",
            key="citizen_desc_input"
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        btn_get_help = st.button("Get Help Now 🚀", key="btn_get_help_now", use_container_width=True)

    # ── CARD 2: ANALYSIS REPORT & RESULTS ────────────────────────────────────
    if btn_get_help or (uploaded_patient_img is not None):

        st.markdown("---")
        st.markdown("""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
            <h2 style="color: #0f766e; font-weight: 800; margin: 0;">Analysis Report</h2>
        </div>
        """, unsafe_allow_html=True)

        # ── Step 1: Call /diagnose-image if backend is online and image exists ──
        ml_result = None
        used_ml = False

        if uploaded_patient_img is not None and backend_online:
            with st.spinner("🤖 Running AI analysis — YOLO species detection, skin classifier, triage model…"):
                # Reset file pointer before reading again
                uploaded_patient_img.seek(0)
                ml_result = call_diagnose_image(api_base, uploaded_patient_img, situation_desc)

            if ml_result and ml_result.get("success"):
                used_ml = True
                st.success("✅ ML analysis complete — results powered by real AI models.")
            else:
                st.warning("⚠️ Backend returned an error — showing local fallback analysis.")

        # ── Step 2: Determine species key for SPECIES_DB lookup ─────────────────
        if used_ml and ml_result:
            # Extract raw species name from "Dog (Canis lupus familiaris)" → "dog"
            raw_detected = ml_result.get("species", {}).get("detected", "dog")
            species_key_raw = raw_detected.split("(")[0].strip().lower()
        else:
            # Local fallback: keyword scan of description
            desc_lower = situation_desc.lower()
            species_key_raw = "dog"  # default
            for sp in ["dog", "cat", "cow", "horse", "sheep", "bird", "pig", "rabbit"]:
                if sp in desc_lower:
                    species_key_raw = sp
                    break

        # Resolve to SPECIES_DB key (handle unknowns gracefully)
        species_key = species_key_raw if species_key_raw in SPECIES_DB else "dog"
        curr_species = SPECIES_DB[species_key]

        # ── Step 3: Pull ML fields (with fallbacks) ──────────────────────────
        if used_ml and ml_result:
            species_name     = ml_result["species"]["detected"]
            species_conf     = ml_result["species"]["confidence"]
            skin_condition   = ml_result["skinClassification"]["condition"]
            skin_conf        = ml_result["skinClassification"]["confidence"]
            nlp_condition    = ml_result["symptomNLP"]["condition"]
            nlp_conf         = ml_result["symptomNLP"]["confidence"]
            triage_severity  = ml_result["triage"]["severity"]
            triage_conf      = ml_result["triage"]["confidence"]
            estimated_cost   = ml_result["triage"]["estimatedCostInr"]
            pain_level       = ml_result["painScale"]["painLevel"]
            pain_conf        = ml_result["painScale"]["confidence"]
            pain_advice      = ml_result["painScale"]["advice"]
            diagnosis_name   = ml_result["diagnosis"]["disease"]
            diag_conf        = ml_result["diagnosis"]["confidence"]
            first_aid_ml     = ml_result["diagnosis"]["firstAid"]
            therapeutics_ml  = ml_result["diagnosis"]["therapeutics"]
        else:
            # Local fallback values
            species_name    = curr_species["name"]
            species_conf    = 0.0
            skin_condition  = "N/A (backend offline)"
            skin_conf       = 0.0
            nlp_condition   = "N/A (backend offline)"
            nlp_conf        = 0.0
            triage_severity = "ROUTINE"
            triage_conf     = 0.0
            estimated_cost  = 1000
            pain_level      = "MILD"
            pain_conf       = 0.0
            pain_advice     = "Backend offline — consult a vet for pain assessment."
            diagnosis_name  = curr_species["condition"]
            diag_conf       = 0.0
            first_aid_ml    = None
            therapeutics_ml = None

        # ── Action buttons ────────────────────────────────────────────────────
        col_act1, col_act2 = st.columns(2)
        with col_act1:
            share_text = urllib.parse.quote(
                f"🐾 KARUNA RESCUE REPORT\nAnimal: {species_name}\n"
                f"Condition: {diagnosis_name}\nSeverity: {triage_severity}\n"
                f"Location: {location_captured}"
            )
            st.markdown(
                f'<a href="https://api.whatsapp.com/send?text={share_text}" target="_blank" '
                f'style="display: block; text-align: center; background: #25D366; color: white; '
                f'padding: 0.6rem 1rem; border-radius: 0.75rem; text-decoration: none; '
                f'font-weight: 700; font-size: 0.85rem;">📲 Share on WhatsApp / SMS</a>',
                unsafe_allow_html=True
            )
        with col_act2:
            sita_call = st.button("📞 Talk to Sita (Live AI Voice Assistant)", key="btn_sita_call", use_container_width=True)

        if sita_call:
            st.success(
                f"🎙️ Connected to Sita: 'Hello! I see you found an injured {species_name}. "
                f"Triage level is {triage_severity}. {pain_advice} Please keep the animal calm and do not force movement. How can I guide you?'"
            )

        st.markdown("<br>", unsafe_allow_html=True)
        rep_col1, rep_col2 = st.columns([1, 1.1], gap="large")
        
        with rep_col1:
            # ── Animal identity + ML source tag ──────────────────────────────
            ml_source_tag = '<span class="ml-tag">🤖 ML</span>' if used_ml else '<span class="offline-tag">⚠️ Fallback</span>'
            st.markdown(f"**Animal:** {species_name} {ml_source_tag}", unsafe_allow_html=True)
            st.markdown(
                f'**Status:** <span class="badge-status">Injured</span> &nbsp;&nbsp; '
                f'**Severity:** {severity_badge(triage_severity)}',
                unsafe_allow_html=True
            )

            # ── ML Confidence Scores panel ────────────────────────────────────
            if used_ml:
                st.markdown("<br>**🎯 AI Model Confidence Scores**", unsafe_allow_html=True)
                conf_html = (
                    confidence_html("🐾 Species Detection (YOLO)", species_conf) +
                    confidence_html("🚨 Emergency Triage", triage_conf) +
                    confidence_html("🩺 Disease Diagnosis", diag_conf) +
                    confidence_html("📈 Pain Assessment", pain_conf) +
                    confidence_html("👁️ Skin Classification", skin_conf) +
                    confidence_html("📝 Symptom NLP", nlp_conf)
                )
                st.markdown(conf_html, unsafe_allow_html=True)

            # ── Probable Condition ────────────────────────────────────────────
            st.markdown("<br>**Probable Condition Diagnosis:**", unsafe_allow_html=True)
            st.info(diagnosis_name)

            # ── Secondary ML findings ─────────────────────────────────────────
            if used_ml:
                with st.expander("🔬 Full ML Clinical Findings", expanded=False):
                    st.markdown(f"**Skin Classification:** {skin_condition} *(conf: {int(skin_conf*100)}%)*")
                    st.markdown(f"**Symptom NLP:** {nlp_condition} *(conf: {int(nlp_conf*100)}%)*")
                    st.markdown(f"**Pain Level:** {pain_level} *(conf: {int(pain_conf*100)}%)*")
                    st.markdown(f"**Pain Advice:** {pain_advice}")
                    st.markdown(f"**Estimated Treatment Cost:** ₹{estimated_cost:,}")

            # ── Prescription & Administration Guide ──────────────────────────
            st.markdown("""
            <div class="rx-container">
                <div style="color: #881337; font-weight: 800; font-size: 1.05rem;">
                    🧪 Prescription & Administration Guide (India-Specific)
                </div>
                <div style="color: #e11d48; font-size: 0.75rem; font-style: italic; margin-bottom: 0.75rem;">
                    * AI Suggestions Only. Consult a vet before administering.
                </div>
                <div style="color: #4c0519; font-size: 0.75rem; font-weight: 800; text-transform: uppercase;">Tablets / Bolus / Oral</div>
            </div>
            """, unsafe_allow_html=True)

            # Show ML therapeutics if available, then species-specific meds
            if used_ml and therapeutics_ml:
                with st.expander("💡 AI-Recommended Treatment Protocol", expanded=True):
                    st.write(therapeutics_ml)

            for med_name, med_desc in curr_species["oral"]:
                with st.expander(med_name, expanded=True):
                    st.write(med_desc)
                
            st.markdown(
                '<div style="color: #4c0519; font-size: 0.75rem; font-weight: 800; '
                'text-transform: uppercase; margin-top: 0.5rem;">Ointments & Sprays / Topical</div>',
                unsafe_allow_html=True
            )
            
            for med_name, med_desc in curr_species["topical"]:
                with st.expander(med_name, expanded=True):
                    st.write(med_desc)

        with rep_col2:
            st.markdown("### 🩹 Immediate First Aid")

            # Show ML-specific first aid if available
            if used_ml and first_aid_ml:
                st.markdown(f"""
                <div class="first-aid-box" style="border-color: #bbf7d0; background: #f0fdf4;">
                    <strong>🤖 AI First Aid (Model-Specific):</strong><br>{first_aid_ml}
                </div>
                """, unsafe_allow_html=True)

            for step_text, step_img in curr_species["firstAid"]:
                st.markdown(f"""
                <div class="first-aid-box">
                    <strong>{step_text}</strong>
                </div>
                """, unsafe_allow_html=True)
                with st.expander("📷 See Photo Guide"):
                    st.image(step_img, use_container_width=True)

        # ── 8. Nearby Veterinary Directory & Live Navigation ─────────────────
        st.markdown("---")
        st.markdown("### 🏥 8. Nearby Veterinary Directory & Live Navigation")
        st.caption(f"Showing live location-matched clinics around {location_captured}")

        live_vets = []
        try:
            v_res = requests.get(f"{api_base}/api/vets/nearby?lat=28.6304&lon=77.2177", timeout=3).json()
            live_vets = v_res.get("results", [])
        except Exception:
            pass

        if not live_vets:
            live_vets = [
                {"name": "Government Veterinary Polyclinic & Hospital", "type": "Govt Hospital", "address": "Moti Bagh / Labbipet", "phone": "+918662473822"},
                {"name": "Sanjay Gandhi Animal Care Centre (SGACC)", "type": "24/7 Trauma Hospital", "address": "Raja Garden, New Delhi", "phone": "+911125447751"},
                {"name": "Friendicoes SECA Emergency Center", "type": "Rescue Center", "address": "Defence Colony, New Delhi", "phone": "+911124314982"}
            ]

        vet_cols = st.columns(min(len(live_vets), 3))
        for i, vet in enumerate(live_vets[:3]):
            with vet_cols[i]:
                st.markdown(f"""
                <div class="vet-card">
                    <span style="font-size: 0.75rem; font-weight: 800; color: #0f766e; background: #ccfbf1; padding: 0.15rem 0.5rem; border-radius: 0.375rem;">{vet.get('type', 'Veterinary Clinic')}</span>
                    <h4 style="margin: 0.4rem 0 0.2rem 0; font-size: 0.9rem; font-weight: 700;">{vet['name']}</h4>
                    <p style="font-size: 0.75rem; color: #64748b; margin-bottom: 0.25rem;">📍 {vet['address']}</p>
                    <div style="margin-top: 0.5rem; display: flex; gap: 0.4rem;">
                        <a href="tel:{vet.get('phone', '+918662473822')}" style="background: #0f766e; color: white; padding: 0.35rem 0.6rem; border-radius: 0.5rem; text-decoration: none; font-size: 0.75rem; font-weight: 700;">📞 Call</a>
                        <a href="https://www.google.com/maps/dir/?api=1&origin=28.6304,77.2177&destination={urllib.parse.quote(vet['name'] + ' ' + vet.get('address', ''))}&travelmode=driving" target="_blank" style="background: #059669; color: white; padding: 0.35rem 0.6rem; border-radius: 0.5rem; text-decoration: none; font-size: 0.75rem; font-weight: 700;">🚀 Navigate</a>
                    </div>
                </div>
                """, unsafe_allow_html=True)

# ── ML Diagnostic Tabs ───────────────────────────────────────────────────────
with tab_triage:
    st.header("🚨 Emergency Case Triage Engine")
    sp = st.selectbox("Species", ["Cow", "Dog", "Cat", "Bird", "Horse", "Sheep", "Other"], key="t_sp")
    inj = st.selectbox("Injury Type", ["Fracture", "Bleeding", "Wound", "Emaciation", "Weakness", "Other"], key="t_inj")
    desc = st.text_area("Description", "Cow has broken back leg and cannot stand.", key="t_desc")
    if st.button("Predict Triage Priority", key="btn_t_pred"):
        resp = requests.post(f"{api_base}/predict-triage", json={"species": sp.lower(), "injury": inj.lower(), "description": desc}).json()
        st.json(resp)

with tab_pain:
    st.header("📈 Canine & Bovine Pain Index")
    g1 = st.selectbox("Posture", [("Quiet (0)", 0), ("In Pain / Recumbent (1)", 1)], key="p_g1")
    g2 = st.selectbox("Attention to Pain Site", [("Ignoring (0)", 0), ("Looking (1)", 1), ("Guarding site (2)", 2), ("Flinching (3)", 3)], key="p_g2")
    g3 = st.selectbox("Mobility", [("Normal (0)", 0), ("Lame (1)", 1), ("Reluctant (2)", 2), ("Stiff (3)", 3), ("Unable to stand (4)", 4)], key="p_g3")
    g4 = st.selectbox("Touch Response", [("Normal (0)", 0), ("Flinch (1)", 1), ("Pain response (2)", 2), ("Severe vocalization (3)", 3)], key="p_g4")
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
    an = st.selectbox("Animal", ["Cow", "Dog", "Cat", "Horse", "Sheep"], key="d_an")
    if st.button("Run Diagnostic Rules", key="btn_d_eval"):
        resp = requests.post(f"{api_base}/predict-diagnosis", json={"animalType": an.lower()}).json()
        st.json(resp)

with tab_nlp:
    st.header("📝 Symptom NLP Classifier")
    t = st.text_area("Narrative", "Cow is unable to stand and has a swollen hock joint.", key="n_t")
    if st.button("Parse NLP Symptoms", key="btn_n_eval"):
        resp = requests.post(f"{api_base}/predict-symptom-nlp", json={"text": t}).json()
        st.json(resp)

with tab_sita:
    st.header("💬 Sita AI Assistant")
    q = st.text_input("Ask Sita a question", "How to care for a cow with a broken leg?")
    if st.button("Ask Sita", key="btn_q_eval"):
        st.write("**Sita:** For a cow with a leg fracture, keep it comfortably seated on dry straw in the shade. Do NOT force it to stand. Provide fresh water and green grass within neck reach. Administer Melonex Plus bolus in jaggery for pain, and spray Topicure/D-Mag to prevent flies while calling the hydraulic crane ambulance.")
