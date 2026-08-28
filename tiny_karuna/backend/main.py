import io
import os
import re
import uuid
import math
from datetime import datetime, timedelta
from typing import Optional, List

import pandas as pd
import numpy as np
from PIL import Image, ImageOps

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Body, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from sqlalchemy import or_
from sqlalchemy.orm import Session, joinedload
from ultralytics import YOLO

# Phase-2 safety stack: quality -> OOD (raw MSP) -> calibrated uncertainty band
from skin_gate import SkinGate

# Database & security utilities
from database import get_db, engine, Base, JWT_SECRET, MONGODB_URI
import db_models
from auth_utils import hash_password, verify_password, create_access_token, create_refresh_token, decode_token, hash_refresh_token

# Initialize database tables
try:
    Base.metadata.create_all(bind=engine)
    print("🏠 PostgreSQL tables verified/created successfully!")
except Exception as e:
    print(f"⚠️ Warning: Database connection/DDL verification failed: {e}")

# Global variables for ML models
triage_model = None
pain_model = None
skin_model = None
diagnosis_model = None
symptom_nlp_model = None
yolo_model = None
skin_gate = None

# Model paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")

# Create uploads folder if not exists
os.makedirs(UPLOADS_DIR, exist_ok=True)

# Team J, Wave 4b upload hardening caps (agent-093 DoS finding: an 8000x8000
# upload caused ~+1.5GB transient RSS; no wire-size or pixel-count cap existed).
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB wire cap
MAX_IMAGE_PIXELS = 20_000_000        # decoded-pixel cap (20 MP)

# COCO mappings & scientific names
SPECIES_CLASSES = {15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow", 14: "bird"}

SCIENTIFIC_SPECIES = {
    "dog": "Canis lupus familiaris",
    "cat": "Felis catus",
    "cow": "Bos taurus / Bos indicus",
    "pig": "Sus scrofa domesticus",
    "horse": "Equus caballus",
    "sheep": "Ovis aries",
    "bird": "Aves (Class)",
    "rabbit": "Oryctolagus cuniculus"
}

CLINICAL_SKIN = {
    "dermatitis": "Atopic Dermatitis",
    "fungal_infections": "Dermatophytosis (Mycosis)",
    "healthy": "Physiologically Normal Profile",
    "hypersensitivity": "Allergic Pruritus",
    "demodicosis": "Demodectic Mange (Acariasis)",
    "ringworm": "Microsporum canis Infestation"
}

CLINICAL_SYMPTOMS = {
    "digestive issues": "Gastroenteritis / Enteropathy",
    "mobility problems": "Locomotor Claudication",
    "parasites": "Ectoparasitic Infestation",
    "ear infections": "Otitis Externa",
    "skin irritations": "Acute Pruritic Lesions"
}

CLINICAL_MEDICINES = {
    "parvovirus": {
        "firstAid": "Immediate Oral Rehydration Salts (ORS) to control dehydration, warm thermal isolation.",
        "therapeutics": "Intravenous Fluid Therapy (Ringer's Lactate), Anti-emetics (Maropitant), Broad-spectrum Antibiotics (Ceftriaxone) to prevent secondary bacteremia."
    },
    "mastitis": {
        "firstAid": "Frequent manual stripping of infected quarters, cold clay compress application.",
        "therapeutics": "Intramammary Antibiotic Infusions (Cloxacillin/Amoxicillin), systemic anti-inflammatories/NSAIDs (Meloxicam)."
    },
    "lumpy skin disease": {
        "firstAid": "Immediate isolation from herd, application of topical antiseptic sprays (Methylene Blue/Povidone Iodine) on skin lesions.",
        "therapeutics": "NSAIDs (Meloxicam or Flunixin Meglumine) for severe pyrexia (fever), secondary antibacterial cover (Oxytetracycline)."
    },
    "influenza": {
        "firstAid": "Complete physical rest in well-ventilated, dust-free stalls.",
        "therapeutics": "Antipyretics (Flunixin Meglumine) for controlling fever, bronchodilators (Clenbuterol) if dyspnea is present."
    },
    "distemper": {
        "firstAid": "Fluid maintenance, clean nasal and ocular discharges with warm sterile saline.",
        "therapeutics": "Antibiotics for secondary bronchial infections, Anticonvulsants (Phenobarbital) if neurological spasms occur."
    },
    "gastroenteritis": {
        "firstAid": "Withhold solid food for 12 hours, offer small frequent sips of electrolyte water.",
        "therapeutics": "Metronidazole (anti-protozoal/antibiotic), gastric protectants (Sucralfate / Bismuth Subsalicylate)."
    },
    "kennel cough": {
        "firstAid": "Tracheal support (use harness instead of collar), humidify atmospheric air.",
        "therapeutics": "Doxycycline (antibiotic) for Bordetella, Bronchodilators, mild antitussives (Dextromethorphan)."
    },
    "peritonitis": {
        "firstAid": "High-protein nutritional support, stress-free environment.",
        "therapeutics": "Experimental antiviral GS-441524 therapy, corticosteroids (Prednisolone) to reduce effusion."
    }
}

app = FastAPI(title="Karuṇā Unified Enterprise API", version="1.0.0")

# Enable wide CORS for Flutter and Web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static uploaded files
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")

@app.get("/health")
@app.get("/")
def health_endpoint():
    return {
        "status": "healthy",
        "yolo_model_loaded": yolo_model is not None,
        "triage_model_loaded": triage_model is not None,
        "pain_model_loaded": pain_model is not None,
        "skin_model_loaded": skin_model is not None,
        "diagnosis_model_loaded": diagnosis_model is not None,
        "symptom_nlp_model_loaded": symptom_nlp_model is not None,
    }

def load_ml_models():
    global triage_model, pain_model, skin_model, diagnosis_model, symptom_nlp_model, yolo_model, skin_gate
    try:
        yolo_model = YOLO("yolov8n.pt")
        print("🐾 Loaded Standard YOLOv8 model successfully!")
    except Exception as e:
        print(f"⚠️ Error loading YOLOv8: {e}")
        
    triage_path = os.path.join(MODELS_DIR, "triage_model.joblib")
    if os.path.exists(triage_path):
        try:
            triage_model = joblib.load(triage_path)
            print("🐾 Loaded Triage Model successfully!")
        except Exception as e:
            print(f"⚠️ Error loading triage model: {e}")
            
    pain_path = os.path.join(MODELS_DIR, "pain_model.joblib")
    if os.path.exists(pain_path):
        try:
            pain_model = joblib.load(pain_path)
            print("🐾 Loaded Pain Model successfully!")
        except Exception as e:
            print(f"⚠️ Error loading pain model: {e}")
            
    skin_path = os.path.join(MODELS_DIR, "skin_classifier.pt")
    if os.path.exists(skin_path):
        try:
            skin_model = YOLO(skin_path)
            print("🐾 Loaded YOLOv8 Skin Disease model successfully!")
        except Exception as e:
            print(f"⚠️ Error loading skin model: {e}")

    # Arm the Phase-2 safety gate on the freshly loaded skin model.
    # Gate unavailable => endpoints fail CLOSED (503), never bypassed.
    skin_gate = None
    if skin_model is not None:
        try:
            skin_gate = SkinGate(skin_model, os.path.join(BASE_DIR, "gate_thresholds.json"))
            print("🛡️ Skin safety gate armed (quality -> OOD -> calibrated uncertainty).")
        except Exception as e:
            print(f"⚠️ Error arming skin safety gate: {e}")

    diag_path = os.path.join(MODELS_DIR, "diagnosis_model.joblib")
    if os.path.exists(diag_path):
        try:
            diagnosis_model = joblib.load(diag_path)
            print("🐾 Loaded Animal Diagnosis Model successfully!")
        except Exception as e:
            print(f"⚠️ Error loading diagnosis model: {e}")

    nlp_path = os.path.join(MODELS_DIR, "symptom_nlp_model.joblib")
    if os.path.exists(nlp_path):
        try:
            symptom_nlp_model = joblib.load(nlp_path)
            print("🐾 Loaded Pet Symptom NLP Model successfully!")
        except Exception as e:
            print(f"⚠️ Error loading symptom NLP model: {e}")

# Load ML libraries & models
import joblib

@app.on_event("startup")
def startup_event():
    load_ml_models()
    # Seed default user roles and test accounts on boot
    db = next(get_db())
    try:
        # Check if database has any users
        if db.query(db_models.User).count() == 0:
            print("🌱 Seeding default database users...")
            
            # Create a default location
            loc = db_models.Location(
                label="KL University, Vaddeswaram",
                address_line_1="Green Fields, Vaddeswaram",
                city="Guntur",
                state="Andhra Pradesh",
                latitude=16.4429,
                longitude=80.6224
            )
            db.add(loc)
            db.commit()
            db.refresh(loc)
            
            # Seed ADMIN
            admin_user = db_models.User(
                name="System Administrator",
                email="admin@karuna.com",
                password_hash=hash_password("admin123"),
                role="ADMIN",
                phone_number="+919999999999",
                location_id=loc.id
            )
            db.add(admin_user)
            
            # Seed NGO Operator
            ngo_user = db_models.User(
                name="Hope Animal Welfare",
                email="ngo@karuna.com",
                password_hash=hash_password("ngo123"),
                role="NGO",
                phone_number="+918888888888",
                location_id=loc.id
            )
            db.add(ngo_user)
            db.commit()
            db.refresh(ngo_user)
            
            # Create NGO record
            ngo_record = db_models.NGO(
                name="Hope Animal Rescue NGO",
                registration_number="NGO-KA-2026-9912",
                email="ngo@karuna.com",
                phone_number="+918888888888",
                description="Primary animal rescue and shelter service.",
                verified=True
            )
            db.add(ngo_record)
            
            # Seed Volunteer
            vol_user = db_models.User(
                name="Rajesh Kumar",
                email="volunteer@karuna.com",
                password_hash=hash_password("volunteer123"),
                role="VOLUNTEER",
                phone_number="+917777777777",
                location_id=loc.id
            )
            db.add(vol_user)
            db.commit()
            db.refresh(vol_user)
            
            vol_record = db_models.Volunteer(
                user_id=vol_user.id,
                phone_number="+917777777777",
                skills="First Aid, Dog Handling",
                status="AVAILABLE"
            )
            db.add(vol_record)
            
            # Seed Citizen
            citizen_user = db_models.User(
                name="Aarav Sharma",
                email="citizen@karuna.com",
                password_hash=hash_password("citizen123"),
                role="CITIZEN",
                phone_number="+916666666666",
                location_id=loc.id
            )
            db.add(citizen_user)
            db.commit()
            print("✅ Database seeding complete!")
    except Exception as e:
        print(f"⚠️ Error seeding database: {e}")
    finally:
        db.close()

# 🔐 Dependency: JWT User Verification
def get_current_user(request: Request, db: Session = Depends(get_db)) -> db_models.User:
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized: Access Token missing")
    
    token = auth_header.split(" ")[1]
    payload = decode_token(token)
    if not payload or payload.get("token_type") != "access":
        raise HTTPException(status_code=401, detail="Unauthorized: Invalid access token")
        
    email = payload.get("sub")
    user = db.query(db_models.User).filter(db_models.User.email == email).first()
    if not user:
        raise HTTPException(status_code=401, detail="Unauthorized: User does not exist")
    return user

# =================================================================
# 🔐 AUTHENTICATION ROUTERS
# =================================================================

@app.post("/api/auth/register")
def register(body: dict = Body(...), db: Session = Depends(get_db)):
    email = str(body.get("email", "")).strip().lower()
    name = str(body.get("name", "")).strip()
    password = str(body.get("password", ""))
    confirm_password = str(body.get("confirmPassword", ""))
    
    if not email or not name or not password:
        raise HTTPException(status_code=400, detail="Missing required registration fields")
        
    # Client contract check: validate passwords match
    if password != confirm_password:
        raise HTTPException(status_code=400, detail="Passwords do not match")
        
    existing = db.query(db_models.User).filter(db_models.User.email == email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email is already registered")
        
    # 🔒 Privilege Escalation Shield (Fixes C2): Force role to CITIZEN
    user = db_models.User(
        name=name,
        email=email,
        password_hash=hash_password(password),
        role="CITIZEN"
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    
    return {
        "message": "User registered successfully",
        "userId": user.id,
        "role": user.role
    }

@app.post("/api/auth/login")
def login(body: dict = Body(...), db: Session = Depends(get_db)):
    email = str(body.get("email", "")).strip().lower()
    password = str(body.get("password", ""))
    
    user = db.query(db_models.User).filter(db_models.User.email == email).first()
    if not user or not verify_password(password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")
        
    access_token = create_access_token({"sub": user.email, "role": user.role})
    refresh_token = create_refresh_token({"sub": user.email, "role": user.role})
    
    # Store refresh token hash (Fixes C4)
    ref_token_hash = hash_refresh_token(refresh_token)
    ref_record = db_models.RefreshToken(
        user_id=user.id,
        token_hash=ref_token_hash,
        expires_at=datetime.utcnow() + timedelta(days=7)
    )
    db.add(ref_record)
    db.commit()
    
    # Return both fields for Android and Web client compatibility (Fixes C3)
    return {
        "accessToken": access_token,
        "token": access_token,
        "tokenType": "Bearer",
        "userId": user.id,
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "role": user.role
    }

@app.post("/api/auth/refresh")
def refresh_token(body: dict = Body(...), db: Session = Depends(get_db)):
    ref_token = body.get("refreshToken")
    if not ref_token:
        raise HTTPException(status_code=400, detail="Refresh Token missing")
        
    payload = decode_token(ref_token)
    if not payload or payload.get("token_type") != "refresh":
        raise HTTPException(status_code=401, detail="Invalid refresh token")
        
    email = payload.get("sub")
    user = db.query(db_models.User).filter(db_models.User.email == email).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
        
    # Generate new access token
    new_access = create_access_token({"sub": user.email, "role": user.role})
    return {
        "accessToken": new_access,
        "token": new_access
    }

@app.get("/api/auth/me")
def get_me(user: db_models.User = Depends(get_current_user)):
    return {
        "id": user.id,
        "userId": user.id,
        "name": user.name,
        "email": user.email,
        "role": user.role,
        "phoneNumber": user.phone_number
    }

# =================================================================
# 📋 RESCUE CASE ROUTERS (Contract-Aligned, Fixes C3)
# =================================================================

# Helper: Format Spring Page object
def make_spring_page(content: list, page: int, size: int, total_elements: int):
    total_pages = math.ceil(total_elements / size) if size > 0 else 0
    return {
        "content": content,
        "totalElements": total_elements,
        "totalPages": total_pages,
        "size": size,
        "number": page,
        "first": page == 0,
        "last": page >= (total_pages - 1)
    }

# Helper: Map DB Case model to contract DTO fields
def format_case_dto(c: db_models.RescueCase) -> dict:
    return {
        "id": c.id,
        "title": c.title,
        "description": c.description,
        "status": c.status.lower(),  # Lowercase status for clients (reported, assigned)
        "severity": c.severity.lower() if c.severity else "routine",
        "location": c.location,
        "animalType": c.animal_type or "dog",
        "imageUrl": c.image_url,
        "imageDataUrl": c.image_url,  # Alias
        "locationLabel": c.location_label or c.location,
        "latitude": c.latitude,
        "longitude": c.longitude,
        "species": c.species,
        "injuryType": c.injury_type,
        "probableCondition": c.probable_condition,
        "firstAidSteps": c.first_aid_steps,
        "estimatedCostInr": c.estimated_cost_inr or 1000,
        "donatedAmountInr": c.donated_amount_inr or 0,
        "notes": c.notes,
        "reporterName": c.reporter.name if c.reporter else "Anonymous",
        "reporterContact": c.reporter.email if c.reporter else "",
        "assignedResponder": c.primary_volunteer.user.name if (c.primary_volunteer and c.primary_volunteer.user) else None,
        "ngo": c.ngo.name if c.ngo else None,
        "createdAt": c.created_at.isoformat() if c.created_at else None
    }

@app.post("/api/cases")
def create_case(body: dict = Body(...), user: db_models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    title = body.get("title", "Stray animal assistance case")
    desc = body.get("description", "")
    
    # Auto-link location if details exist
    loc_id = None
    lat = body.get("latitude")
    lon = body.get("longitude")
    loc_label = body.get("locationLabel", body.get("location", "Unknown Street"))
    
    if lat is not None and lon is not None:
        loc = db_models.Location(
            label=loc_label,
            latitude=lat,
            longitude=lon
        )
        db.add(loc)
        db.commit()
        db.refresh(loc)
        loc_id = loc.id

    c = db_models.RescueCase(
        title=title,
        description=desc,
        status="reported",
        location=loc_label,
        reporter_id=user.id,
        animal_type=body.get("species", "dog"),
        severity=body.get("priority", "ROUTINE").lower(),
        image_url=body.get("imageUrl"),
        location_label=loc_label,
        latitude=lat,
        longitude=lon,
        species=body.get("species"),
        injury_type=body.get("injuryType"),
        probable_condition=body.get("probableCondition"),
        first_aid_steps=body.get("firstAidSteps"),
        estimated_cost_inr=body.get("estimatedCostInr"),
        notes=body.get("notes")
    )
    db.add(c)
    db.commit()
    db.refresh(c)
    return format_case_dto(c)

@app.get("/api/cases")
def list_cases(
    page: int = 0,
    size: int = 20,
    status: Optional[str] = None,
    ngoId: Optional[int] = None,
    reporterId: Optional[int] = None,
    db: Session = Depends(get_db)
):
    query = db.query(db_models.RescueCase).options(
        joinedload(db_models.RescueCase.reporter),
        joinedload(db_models.RescueCase.primary_volunteer).joinedload(db_models.Volunteer.user),
        joinedload(db_models.RescueCase.ngo)
    )
    
    if status:
        query = query.filter(db_models.RescueCase.status == status.lower())
    if ngoId:
        query = query.filter(db_models.RescueCase.ngo_id == ngoId)
    if reporterId:
        query = query.filter(db_models.RescueCase.reporter_id == reporterId)
        
    total = query.count()
    results = query.order_by(db_models.RescueCase.created_at.desc()).offset(page * size).limit(size).all()
    
    content = [format_case_dto(x) for x in results]
    return make_spring_page(content, page, size, total)

@app.get("/api/cases/open")
def list_open_cases(page: int = 0, size: int = 20, db: Session = Depends(get_db)):
    return list_cases(page=page, size=size, status="reported", db=db)

@app.get("/api/cases/my")
def list_my_cases(page: int = 0, size: int = 20, user: db_models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    return list_cases(page=page, size=size, reporterId=user.id, db=db)

@app.get("/api/cases/{id}")
def get_case(id: int, db: Session = Depends(get_db)):
    c = db.query(db_models.RescueCase).options(
        joinedload(db_models.RescueCase.reporter),
        joinedload(db_models.RescueCase.primary_volunteer).joinedload(db_models.Volunteer.user),
        joinedload(db_models.RescueCase.ngo)
    ).filter(db_models.RescueCase.id == id).first()
    
    if not c:
        raise HTTPException(status_code=404, detail="Case not found")
    return format_case_dto(c)

@app.put("/api/cases/{id}")
@app.patch("/api/cases/{id}")
def update_case(id: int, body: dict = Body(...), db: Session = Depends(get_db)):
    c = db.query(db_models.RescueCase).filter(db_models.RescueCase.id == id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Case not found")
        
    for key, val in body.items():
        if key == "notes":
            c.notes = val
        elif key == "status":
            c.status = str(val).lower()
        elif key == "estimatedCostInr":
            c.estimated_cost_inr = int(val)
            
    db.commit()
    db.refresh(c)
    return format_case_dto(c)

@app.post("/api/cases/{id}/status")
def advance_status(id: int, body: dict = Body(...), db: Session = Depends(get_db)):
    status = body.get("status")
    if not status:
        raise HTTPException(status_code=400, detail="Missing status parameter")
        
    c = db.query(db_models.RescueCase).filter(db_models.RescueCase.id == id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Case not found")
        
    c.status = status.lower()
    db.commit()
    db.refresh(c)
    return format_case_dto(c)

# 📍 Haversine dispatch router: Matches case to the nearest available volunteer
@app.post("/api/cases/{id}/assign")
def assign_case(id: int, body: dict = Body(...), db: Session = Depends(get_db)):
    c = db.query(db_models.RescueCase).filter(db_models.RescueCase.id == id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Case not found")
        
    # Check if direct primaryVolunteerId is sent by client (Fixes C3)
    volunteer_id = body.get("primaryVolunteerId")
    if volunteer_id:
        vol = db.query(db_models.Volunteer).filter(db_models.Volunteer.id == volunteer_id).first()
        if vol:
            c.primary_volunteer_id = vol.id
            c.status = "assigned"
            db.commit()
            db.refresh(c)
            return format_case_dto(c)

    # Fallback: Autonomous Haversine matching
    volunteers = db.query(db_models.Volunteer).filter(
        db_models.Volunteer.status == "AVAILABLE",
        db_models.Volunteer.active == True
    ).all()
    
    if not volunteers:
        raise HTTPException(status_code=400, detail="No available volunteers found")
        
    # Run Haversine matching
    case_lat = c.latitude or 16.4429
    case_lon = c.longitude or 80.6224
    
    best_vol = None
    best_score = float('inf')
    
    for v in volunteers:
        # Get volunteer location (fallback to KL university base if null)
        v_lat = 16.4429
        v_lon = 80.6224
        
        # Calculate Haversine distance
        dlat = math.radians(v_lat - case_lat)
        dlon = math.radians(v_lon - case_lon)
        a = math.sin(dlat/2)**2 + math.cos(math.radians(case_lat)) * math.cos(math.radians(v_lat)) * math.sin(dlon/2)**2
        dist = 2 * 6371 * math.asin(math.sqrt(a)) # distance in km
        
        # Calculate active caseload penalty (prevent burnout)
        active_cases_count = db.query(db_models.RescueCase).filter(
            db_models.RescueCase.primary_volunteer_id == v.id,
            db_models.RescueCase.status == "assigned"
        ).count()
        
        score = dist + (active_cases_count * 2.5) # 2.5km penalty per active case
        
        if score < best_score:
            best_score = score
            best_vol = v

    if best_vol:
        c.primary_volunteer_id = best_vol.id
        c.status = "assigned"
        # Mark volunteer busy
        best_vol.status = "BUSY"
        db.commit()
        db.refresh(c)
        return format_case_dto(c)
        
    raise HTTPException(status_code=400, detail="No suitable volunteer could be matched")

# =================================================================
# 📸 IMAGE UPLOAD ROUTERS (Fixes C3)
# =================================================================

@app.post("/api/upload/image")
async def upload_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are permitted")
        
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    unique_filename = f"{uuid.uuid4()}{ext}"
    dest_path = os.path.join(UPLOADS_DIR, unique_filename)
    
    try:
        content = await file.read()
        with open(dest_path, "wb") as f:
            f.write(content)
            
        image_url = f"http://localhost:8081/uploads/{unique_filename}"
        return {
            "imageUrl": image_url,
            "filename": unique_filename
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

# =================================================================
# 🏢 NGO, VOLUNTEER, & VET REGISTRIES
# =================================================================

@app.get("/api/ngos")
def list_ngos(db: Session = Depends(get_db)):
    ngos = db.query(db_models.NGO).filter(db_models.NGO.active == True).all()
    return [{
        "id": x.id,
        "name": x.name,
        "registrationNumber": x.registration_number,
        "email": x.email,
        "phoneNumber": x.phone_number,
        "verified": x.verified
    } for x in ngos]

@app.get("/api/volunteers")
def list_volunteers(db: Session = Depends(get_db)):
    volunteers = db.query(db_models.Volunteer).filter(db_models.Volunteer.active == True).all()
    return [{
        "id": x.id,
        "userId": x.user_id,
        "name": x.user.name if x.user else "Unknown Volunteer",
        "email": x.user.email if x.user else "",
        "status": x.status,
        "skills": x.skills
    } for x in volunteers]

# =================================================================
# 💸 DONATION ROUTERS (Fixes C3)
# =================================================================

@app.post("/api/donations")
def create_donation(body: dict = Body(...), user: db_models.User = Depends(get_current_user), db: Session = Depends(get_db)):
    case_id = body.get("caseId")
    amount = float(body.get("amount", 0))
    
    if not case_id or amount <= 0:
        raise HTTPException(status_code=400, detail="Invalid donation parameters")
        
    c = db.query(db_models.RescueCase).filter(db_models.RescueCase.id == case_id).first()
    if not c:
        raise HTTPException(status_code=404, detail="Case not found")
        
    donation = db_models.Donation(
        donor_id=user.id,
        case_id=c.id,
        amount=amount,
        currency="INR",
        status="completed"
    )
    db.add(donation)
    
    # Increment the case's donated ledger!
    c.donated_amount_inr = (c.donated_amount_inr or 0) + int(amount)
    
    db.commit()
    db.refresh(donation)
    
    return {
        "id": donation.id,
        "caseId": donation.case_id,
        "amount": float(donation.amount),
        "status": donation.status,
        "donorName": user.name
    }

@app.get("/api/donations/case/{case_id}")
def get_donations_for_case(case_id: int, db: Session = Depends(get_db)):
    results = db.query(db_models.Donation).options(joinedload(db_models.Donation.donor)).filter(db_models.Donation.case_id == case_id).all()
    return [{
        "id": x.id,
        "amount": float(x.amount),
        "donorName": x.donor.name if x.donor else "Anonymous",
        "createdAt": x.created_at.isoformat() if x.created_at else None
    } for x in results]

# =================================================================
# 🧬 AI CLINICAL PIPELINE DIAGNOSTIC ENDPOINTS
# =================================================================

def _prepare_image(contents: bytes) -> Image.Image:
    """Decode upload bytes into an RGB PIL image — Team J (Wave 4b) hardening:
    - decoded-pixel DoS cap BEFORE full decode (agent-093: 8000x8000 upload
      -> ~+1.5GB transient RSS); raises HTTP 413 when over MAX_IMAGE_PIXELS.
    - EXIF orientation applied (agent-093 LOW: JPEGs were assessed sideways).
    - alpha flattened onto white (agent-093: fully-transparent PNGs gamed the
      sharpness check with invisible garbage RGB).
    Decode errors propagate to the caller (converted to a sanitized 400 there).
    """
    image = Image.open(io.BytesIO(contents))
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail="Uploaded image exceeds the maximum supported resolution.")
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return image.convert("RGB")


def _coerce_float(value, field: str, lo: float = None, hi: float = None, lo_exclusive: bool = False) -> float:
    """Team J (agent-086 type-juggling fix): non-numeric, non-finite or
    out-of-range input yields a sanitized HTTP 422 instead of an unhandled 500."""
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(status_code=422, detail=f"Field '{field}' must be a valid number.")
    if not math.isfinite(v):
        raise HTTPException(status_code=422, detail=f"Field '{field}' must be a valid number.")
    if lo is not None and (v <= lo if lo_exclusive else v < lo):
        raise HTTPException(status_code=422, detail=f"Field '{field}' is outside the allowed range.")
    if hi is not None and v > hi:
        raise HTTPException(status_code=422, detail=f"Field '{field}' is outside the allowed range.")
    return v


def _coerce_int(value, field: str) -> int:
    """Team J (agent-086 type-juggling fix): see _coerce_float."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        raise HTTPException(status_code=422, detail=f"Field '{field}' must be a valid integer.")

@app.post("/diagnose-image")
@app.post("/api/ai/analyze-photo")
async def diagnose_image(
    file: UploadFile = File(...),
    description: str = Form("Injured animal on street")
):
    global yolo_model, skin_model, symptom_nlp_model, triage_model, pain_model, diagnosis_model
    
    try:
        contents = await file.read()
        # Team J (agent-093): wire-size DoS cap before any decode work.
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds the maximum allowed size (10 MB).")
        try:
            image = _prepare_image(contents)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid or supported image.")
        desc_text = str(description).strip()

        # Skin classifier is the core of image diagnosis: fail CLOSED when unavailable
        # (previously this silently returned "Healthy"/0.0 — see OOS evaluation audit).
        if skin_model is None:
            raise HTTPException(status_code=503, detail="Skin classification model is unavailable. Image diagnosis is temporarily disabled.")
        # Fail CLOSED when the safety gate is not armed: never serve ungated output.
        if skin_gate is None:
            raise HTTPException(status_code=503, detail="Skin safety gate is unavailable. Image diagnosis is temporarily disabled.")

        # Phase-2 safety gate: quality -> OOD (raw MSP) -> calibrated uncertainty.
        # Rejections return HTTP 200 with a status:'rejected' body (client-compatible).
        gate_result = skin_gate.evaluate(image)
        if gate_result["status"] == "rejected":
            return gate_result
        
        # 1. Species Detection (YOLOv8 Standard)
        detected_species = "dog"  # Default fallback
        species_conf = 0.5
        
        if yolo_model is not None:
            yolo_results = yolo_model(image)
            for result in yolo_results:
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    if cls_id in SPECIES_CLASSES:
                        detected_species = SPECIES_CLASSES[cls_id]
                        species_conf = float(box.conf[0])
                        break
        
        # Override species if explicitly mentioned in description text.
        # Word-boundary matching: prevents 'cat' matching inside 'cattle'/'cataract' etc.
        desc_lower = desc_text.lower()
        for sp in ["dog", "cat", "cow", "horse", "sheep", "bird", "pig", "rabbit"]:
            if re.search(rf"\b{sp}\b", desc_lower):
                detected_species = sp
                species_conf = 1.0
                break

        # Brackets styling: "Dog (Canis lupus familiaris)"
        sci_name = SCIENTIFIC_SPECIES.get(detected_species, "Animal")
        formatted_species = f"{detected_species.capitalize()} ({sci_name})"

        # 2. Skin Disease Classification (YOLOv8-cls)
        # Dedup (agent-087 double-inference finding): reuse the safety gate's
        # own forward pass. status == "ok" guarantees the gate ran inference on
        # this exact image; top1 label/conf are identical to a fresh call.
        skin_condition = gate_result["top1_label"]
        skin_conf = gate_result["top1_conf_raw"]
        
        # Robust clinical lookup
        skin_key = skin_condition.lower().strip()
        clinical_skin_name = CLINICAL_SKIN.get(skin_key, skin_condition)
        clean_first_skin = skin_condition.replace("_", " ").capitalize()
        formatted_skin = f"{clean_first_skin} ({clinical_skin_name})"

        # 3. Symptom NLP Parsing
        nlp_condition = "Unknown"
        nlp_conf = 0.0
        
        if symptom_nlp_model is not None:
            input_series = pd.Series([desc_text])
            nlp_pred = symptom_nlp_model.predict(input_series)[0]
            nlp_probs = symptom_nlp_model.predict_proba(input_series)[0]
            nlp_conf = float(max(nlp_probs))
            nlp_condition = nlp_pred

        # Robust NLP lookup
        nlp_key = nlp_condition.lower().strip()
        clinical_symptom_name = CLINICAL_SYMPTOMS.get(nlp_key, nlp_condition)
        clean_first_nlp = nlp_condition.replace("_", " ").capitalize()
        formatted_symptom = f"{clean_first_nlp} ({clinical_symptom_name})"

        # 4. Emergency Triage Urgency Predictor
        triage_severity = "routine"
        triage_conf = 0.0
        
        if triage_model is not None:
            # Map skin condition to core triage injury type
            injury_mapping = {
                "Dermatitis": "skin_issue",
                "Fungal_infections": "skin_issue",
                "demodicosis": "skin_issue",
                "ringworm": "skin_issue",
                "Hypersensitivity": "skin_issue",
                "Healthy": "other"
            }
            mapped_injury = injury_mapping.get(skin_condition, "injury")
            
            # NLP keyword adjustments for emergency triage
            if "bleed" in desc_lower: mapped_injury = "bleeding"
            elif "fracture" in desc_lower or "broken" in desc_lower or "limp" in desc_lower: mapped_injury = "fracture"
            elif "wound" in desc_lower: mapped_injury = "wound"
            elif "starv" in desc_lower or "weak" in desc_lower: mapped_injury = "emaciation"
            
            input_triage = pd.DataFrame([{
                "species": detected_species,
                "injury": mapped_injury,
                "desc": desc_text
            }])
            triage_severity = triage_model.predict(input_triage)[0]
            triage_probs = triage_model.predict_proba(input_triage)[0]
            triage_conf = float(max(triage_probs))

        # 5. Canine Clinical Pain Index
        pain_level = "mild"
        pain_conf = 0.0
        pain_advice = "No immediate pain medication indicated. Monitor closely."
        
        # Default vital baselines depending on emergency severity
        def_temp = 39.7 if triage_severity == "critical" else (39.1 if triage_severity == "urgent" else 38.5)
        def_hr = 140 if triage_severity == "critical" else (115 if triage_severity == "urgent" else 100)
        
        if pain_model is not None:
            # Extract GCPS points based on description details
            gcps_1 = 1 if ("cry" in desc_lower or "whimper" in desc_lower) else 0
            gcps_2 = 2 if ("lick" in desc_lower or "bite" in desc_lower) else (1 if "look" in desc_lower else 0)
            gcps_3 = 2 if ("limp" in desc_lower or "lame" in desc_lower) else 0
            gcps_4 = 2 if ("flinch" in desc_lower or "pain" in desc_lower) else 0
            
            input_pain = pd.DataFrame([{
                "Breed": "unknown_breed",
                "Sex": "unknown_sex",
                "Neuter status": "unknown_status",
                "Weight": 15.0,
                "gcps_1": gcps_1,
                "gcps_2": gcps_2,
                "gcps_3": gcps_3,
                "gcps_4": gcps_4,
                "temperature": def_temp,
                "heart_rate": float(def_hr)
            }])
            pain_level = pain_model.predict(input_pain)[0]
            pain_probs = pain_model.predict_proba(input_pain)[0]
            pain_conf = float(max(pain_probs))
            
            if pain_level == "moderate":
                pain_advice = "Moderate pain. Limit somatic stress, keep isolated, and consult a vet."
            elif pain_level == "severe":
                pain_advice = "CRITICAL WARNING: Severe somatic pain. Immediate veterinary analgesia is indicated."

        # 6. Multi-Symptom Vet Diagnosis Predictor
        diagnosed_disease = "Gastroenteritis"
        diag_conf = 0.0
        
        if diagnosis_model is not None:
            # Determine symptom flags based on NLP and text keywords
            has_appetite_loss = 1 if ("appetite" in desc_lower or "eat" in desc_lower) else 0
            has_vomiting = 1 if "vomit" in desc_lower else 0
            has_diarrhea = 1 if "diarrhea" in desc_lower else 0
            has_coughing = 1 if "cough" in desc_lower else 0
            has_breathing = 1 if ("breath" in desc_lower or "gasp" in desc_lower) else 0
            has_lameness = 1 if ("limp" in desc_lower or "lame" in desc_lower) else 0
            has_lesions = 1 if (skin_condition != "Healthy" or "skin" in desc_lower or "wound" in desc_lower) else 0
            has_nasal = 1 if "nasal" in desc_lower else 0
            has_eye = 1 if "eye" in desc_lower else 0
            
            input_diag = pd.DataFrame([{
                'Animal_Type': detected_species.capitalize(),
                'Breed': 'Unknown',
                'Gender': 'Unknown',
                'Age': 3.0,
                'Weight': 15.0,
                'Body_Temperature': def_temp,
                'Heart_Rate': float(def_hr),
                'Symptom_1': 'None',
                'Symptom_2': 'None',
                'Symptom_3': 'None',
                'Symptom_4': 'None',
                'Appetite_Loss': has_appetite_loss,
                'Vomiting': has_vomiting,
                'Diarrhea': has_diarrhea,
                'Coughing': has_coughing,
                'Labored_Breathing': has_breathing,
                'Lameness': has_lameness,
                'Skin_Lesions': has_lesions,
                'Nasal_Discharge': has_nasal,
                'Eye_Discharge': has_eye
            }])
            diagnosed_disease = diagnosis_model.predict(input_diag)[0]
            diag_probs = diagnosis_model.predict_proba(input_diag)[0]
            diag_conf = float(max(diag_probs))
            
        cost = 5000 if triage_severity == "critical" else (2500 if triage_severity == "urgent" else 1000)
        
        # Robust disease therapeutics lookup (case-insensitive & partial matching)
        diag_clean = diagnosed_disease.lower().strip()
        med_info = None
        for key, val in CLINICAL_MEDICINES.items():
            if key in diag_clean or diag_clean in key:
                med_info = val
                break
                
        if med_info is None:
            med_info = {
                "firstAid": "Offer clean water, restrict physical movement, and isolate from healthy animals.",
                "therapeutics": "Conduct formal veterinary screening. No generic prescription drugs recommended without direct physical assessment."
            }

        return {
            "success": True,
            "verdict": gate_result["verdict"],
            "quality": gate_result["quality"],
            "oodScore": gate_result["oodScore"],
            "calibratedConfidence": gate_result["calibratedConfidence"],
            "uncertain": gate_result["uncertain"],
            "escalate": gate_result["escalate"],
            "species": {
                "detected": formatted_species,
                "confidence": species_conf
            },
            "skinClassification": {
                "condition": formatted_skin,
                "confidence": skin_conf,
                "uncertain": skin_conf < 0.5,
                "lowConfidenceWarning": (gate_result["message"] if gate_result["uncertain"] else ("Low model confidence — treat this result as unreliable and consult a veterinarian." if skin_conf < 0.5 else None))
            },
            "symptomNLP": {
                "condition": formatted_symptom,
                "confidence": nlp_conf
            },
            "triage": {
                "severity": triage_severity.upper(),
                "confidence": triage_conf,
                "estimatedCostInr": cost
            },
            "painScale": {
                "painLevel": pain_level.upper(),
                "confidence": pain_conf,
                "advice": pain_advice
            },
            "diagnosis": {
                "disease": diagnosed_disease,
                "confidence": diag_conf,
                "firstAid": med_info["firstAid"],
                "therapeutics": med_info["therapeutics"]
            },
            "modelsUsed": {
                "species_yolo": yolo_model is not None,
                "skin_classifier": skin_model is not None,
                "symptom_nlp": symptom_nlp_model is not None,
                "triage": triage_model is not None,
                "pain": pain_model is not None,
                "diagnosis": diagnosis_model is not None
            }
        }

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Image diagnosis failed due to an internal error.")

@app.post("/predict-triage")
@app.post("/api/ai/analyze")
async def predict_triage_endpoint(body: dict = Body(...)):
    global triage_model
    species = str(body.get("species", "dog")).lower().strip()
    injury_type = str(body.get("injuryType", body.get("injury_type", "injury"))).lower().strip()
    description = str(body.get("description", ""))
    
    if triage_model is None:
        raise HTTPException(status_code=503, detail="Triage model is unavailable.")
    try:
        input_df = pd.DataFrame([{
            "species": species,
            "injury": injury_type,
            "desc": description
        }])
        prediction = triage_model.predict(input_df)[0]
        probs = triage_model.predict_proba(input_df)[0]
        conf = float(max(probs))
    except Exception:
        raise HTTPException(status_code=502, detail="Triage inference failed.")
        
    cost = 5000 if prediction == "critical" else (2500 if prediction == "urgent" else 1000)
    return {
        "severity": prediction.upper(),
        "confidence": conf,
        "estimatedCostInr": cost,
        "probableCondition": f"Injured {species} showing signs of {injury_type.replace('_', ' ')}",
        "firstAidSteps": ["Keep the animal warm", "Apply pressure to wounds", "Call local vet/NGO"]
    }

@app.post("/predict-pain")
async def predict_pain_endpoint(body: dict = Body(...)):
    global pain_model
    breed = str(body.get("breed", "unknown_breed")).lower().strip()
    sex = str(body.get("sex", "unknown_sex")).lower().strip()
    neuter_status = str(body.get("neuterStatus", "unknown_status")).lower().strip()
    # Team J (agent-086): sanitized 422 on type-juggled / out-of-range numerics.
    weight = _coerce_float(body.get("weight", 15.0), "weight", lo=0.0, lo_exclusive=True)
    gcps_1 = _coerce_int(body.get("gcps1", 0), "gcps1")
    gcps_2 = _coerce_int(body.get("gcps2", 0), "gcps2")
    gcps_3 = _coerce_int(body.get("gcps3", 0), "gcps3")
    gcps_4 = _coerce_int(body.get("gcps4", 0), "gcps4")
    temperature = _coerce_float(body.get("temperature", 38.5), "temperature", lo=30.0, hi=45.0)
    heart_rate = _coerce_float(body.get("heartRate", 100.0), "heartRate", lo=20.0, hi=300.0)
    
    if pain_model is None:
        raise HTTPException(status_code=503, detail="Pain model is unavailable.")
    try:
        input_df = pd.DataFrame([{
            "Breed": breed,
            "Sex": sex,
            "Neuter status": neuter_status,
            "Weight": weight,
            "gcps_1": gcps_1,
            "gcps_2": gcps_2,
            "gcps_3": gcps_3,
            "gcps_4": gcps_4,
            "temperature": temperature,
            "heart_rate": heart_rate
        }])
        prediction = pain_model.predict(input_df)[0]
        probs = pain_model.predict_proba(input_df)[0]
        conf = float(max(probs))
    except Exception:
        raise HTTPException(status_code=502, detail="Pain inference failed.")
        
    advice = "No immediate pain medication indicated. Monitor closely."
    if prediction == "moderate":
        advice = "Moderate pain. Limit somatic stress, keep isolated, and consult a vet."
    elif prediction == "severe":
        advice = "CRITICAL WARNING: Severe somatic pain. Immediate veterinary analgesia is indicated."
        
    return {
        "painLevel": prediction.upper(),
        "confidence": conf,
        "advice": advice
    }

@app.post("/predict-skin")
async def predict_skin_endpoint(file: UploadFile = File(...)):
    global skin_model, skin_gate

    # Fail CLOSED: never report a fabricated "Healthy" when the model is down
    # (previously returned HTTP 200 "Healthy"/0.0 — critical fail-open flaw
    # identified by the OOS evaluation, see karuna-oos-evaluation/audit_report.json).
    if skin_model is None:
        raise HTTPException(status_code=503, detail="Skin classification model is unavailable.")
    # Fail CLOSED when the safety gate is not armed: never serve ungated output.
    if skin_gate is None:
        raise HTTPException(status_code=503, detail="Skin safety gate is unavailable. Image screening is temporarily disabled.")

    try:
        contents = await file.read()
        # Team J (agent-093): wire-size DoS cap before any decode work.
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds the maximum allowed size (10 MB).")
        try:
            image = _prepare_image(contents)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid or supported image.")

        # Phase-2 safety gate: quality -> OOD (raw MSP) -> calibrated uncertainty.
        # Rejections return HTTP 200 with a status:'rejected' body (client-compatible).
        gate_result = skin_gate.evaluate(image)
        if gate_result["status"] == "rejected":
            return gate_result

        # Dedup (agent-087 double-inference finding): reuse the gate's forward
        # pass — identical top1 label/conf to a fresh skin_model(image) call.
        skin_condition = gate_result["top1_label"]
        skin_conf = gate_result["top1_conf_raw"]

        skin_key = skin_condition.lower().strip()
        clinical_skin_name = CLINICAL_SKIN.get(skin_key, skin_condition)
        clean_first_skin = skin_condition.replace("_", " ").capitalize()
        formatted_skin = f"{clean_first_skin} ({clinical_skin_name})"

        # Input-quality gate: the classifier was trained at 128px; far smaller
        # sources lose lesion texture and collapse to overconfident predictions.
        quality_warning = None
        if max(image.size) < 96:
            quality_warning = "Image resolution is very low; skin-condition predictions on low-resolution images are unreliable."

        # `uncertain`/`escalate` are driven by the Phase-2 gate's calibrated
        # uncertainty band (supersedes the old raw-conf < 0.5 heuristic).
        uncertain = gate_result["uncertain"]
        if uncertain:
            low_conf_warning = gate_result["message"]  # vet-confirmation wording
        else:
            low_conf_warning = ("Low model confidence — treat this result as unreliable and consult a veterinarian." if skin_conf < 0.5 else None)
        return {
            "skinClass": clean_first_skin,
            "confidence": skin_conf,
            "uncertain": uncertain,
            "lowConfidenceWarning": low_conf_warning,
            "inputQualityWarning": quality_warning,
            "message": f"Identified skin condition: {formatted_skin}.",
            "verdict": gate_result["verdict"],
            "quality": gate_result["quality"],
            "oodScore": gate_result["oodScore"],
            "calibratedConfidence": gate_result["calibratedConfidence"],
            "escalate": gate_result["escalate"],
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="Skin classification failed due to an internal error.")

@app.post("/predict-diagnosis")
async def predict_diagnosis_endpoint(body: dict = Body(...)):
    global diagnosis_model
    animal_type = str(body.get("animalType", "dog")).capitalize().strip()
    breed = str(body.get("breed", "Unknown"))
    gender = str(body.get("gender", "Unknown"))
    # Team J (agent-086): sanitized 422 on type-juggled / out-of-range numerics.
    age = _coerce_float(body.get("age", 3.0), "age", lo=0.0, hi=60.0)
    weight = _coerce_float(body.get("weight", 15.0), "weight", lo=0.0, lo_exclusive=True)
    temperature = _coerce_float(body.get("temperature", 38.5), "temperature", lo=30.0, hi=45.0)
    heart_rate = _coerce_float(body.get("heartRate", 100.0), "heartRate", lo=20.0, hi=300.0)
    appetite_loss = _coerce_int(body.get("appetiteLoss", 0), "appetiteLoss")
    vomiting = _coerce_int(body.get("vomiting", 0), "vomiting")
    diarrhea = _coerce_int(body.get("diarrhea", 0), "diarrhea")
    coughing = _coerce_int(body.get("coughing", 0), "coughing")
    labored_breathing = _coerce_int(body.get("laboredBreathing", 0), "laboredBreathing")
    lameness = _coerce_int(body.get("lameness", 0), "lameness")
    skin_lesions = _coerce_int(body.get("skinLesions", 0), "skinLesions")
    nasal_discharge = _coerce_int(body.get("nasalDischarge", 0), "nasalDischarge")
    eye_discharge = _coerce_int(body.get("eyeDischarge", 0), "eyeDischarge")
    
    if diagnosis_model is None:
        raise HTTPException(status_code=503, detail="Diagnosis model is unavailable.")
    try:
        input_df = pd.DataFrame([{
            'Animal_Type': animal_type,
            'Breed': breed,
            'Gender': gender,
            'Age': age,
            'Weight': weight,
            'Body_Temperature': temperature,
            'Heart_Rate': heart_rate,
            'Symptom_1': 'None',
            'Symptom_2': 'None',
            'Symptom_3': 'None',
            'Symptom_4': 'None',
            'Appetite_Loss': appetite_loss,
            'Vomiting': vomiting,
            'Diarrhea': diarrhea,
            'Coughing': coughing,
            'Labored_Breathing': labored_breathing,
            'Lameness': lameness,
            'Skin_Lesions': skin_lesions,
            'Nasal_Discharge': nasal_discharge,
            'Eye_Discharge': eye_discharge
        }])
        prediction = diagnosis_model.predict(input_df)[0]
        probs = diagnosis_model.predict_proba(input_df)[0]
        conf = float(max(probs))
    except Exception:
        raise HTTPException(status_code=502, detail="Diagnosis inference failed.")
        
    diag_clean = prediction.lower().strip()
    med_info = None
    for key, val in CLINICAL_MEDICINES.items():
        if key in diag_clean or diag_clean in key:
            med_info = val
            break
            
    if med_info is None:
        med_info = {
            "firstAid": "Offer clean water, restrict movement, and isolate from healthy animals.",
            "therapeutics": "Conduct formal veterinary screening. No generic prescription drugs recommended."
        }
    
    return {
        "disease": prediction,
        "confidence": conf,
        "firstAid": med_info["firstAid"],
        "therapeutics": med_info["therapeutics"],
        "recommendation": f"Consult a veterinarian. Suspected condition: {prediction}."
    }

@app.post("/predict-symptom-nlp")
async def predict_symptom_nlp_endpoint(body: dict = Body(...)):
    global symptom_nlp_model
    text = str(body.get("text", ""))
    
    if symptom_nlp_model is None:
        raise HTTPException(status_code=503, detail="Symptom NLP model is unavailable.")
    try:
        input_series = pd.Series([text])
        prediction = symptom_nlp_model.predict(input_series)[0]
        probs = symptom_nlp_model.predict_proba(input_series)[0]
        conf = float(max(probs))
    except Exception:
        raise HTTPException(status_code=502, detail="Symptom NLP inference failed.")
        
    nlp_key = prediction.lower().strip()
    clinical_symptom_name = CLINICAL_SYMPTOMS.get(nlp_key, prediction)
    clean_first_nlp = prediction.replace("_", " ").capitalize()
    formatted_symptom = f"{clean_first_nlp} ({clinical_symptom_name})"
    
    return {
        "condition": clean_first_nlp,
        "confidence": conf,
        "summary": f"Text classified as {formatted_symptom}."
    }

@app.post("/api/ai/firstaid")
async def first_aid_legacy(body: dict = Body(...)):
    """
    Sita AI -- Groq (llama-3.3-70b-versatile) -> Gemini 1.5 Flash -> species fallback.
    Get free Groq key (no CC): https://console.groq.com/keys
    """
    import httpx as _httpx

    species = str(body.get("species", "animal")).strip()
    injury = str(body.get("injuryDescription", "")).strip()
    location_ctx = str(body.get("locationContext", "street / public place")).strip()
    language = str(body.get("language", "English")).strip()

    system_prompt = (
        "You are Sita, a warm and calm AI animal rescue guide for Karuna -- "
        "an Indian street animal rescue platform. "
        "You help citizens who have found injured stray animals. "
        "Respond in clear, simple language a non-expert can follow on the street. "
        "If the user writes in Hindi or Telugu, reply in the same language. "
        "Keep replies concise: 3-5 numbered steps maximum. "
        "Never recommend home surgery. Always advise contacting a local vet or NGO."
    )
    user_message = (
        f"Animal: {species}\n"
        f"Situation: {injury}\n"
        f"Location: {location_ctx}\n"
        f"Language preference: {language}\n\n"
        "What should the person do right now? Give numbered steps."
    )

    def _parse(text):
        parsed = [
            l.strip().lstrip("*-+\xe2\x80\xa2123456789. ").strip()
            for l in text.splitlines()
            if l.strip() and len(l.strip()) > 10
        ]
        return parsed if parsed else [text.strip()]

    # 1. Groq (fastest, free, no CC needed)
    groq_key = os.getenv("GROQ_API_KEY", "")
    if groq_key:
        try:
            async with _httpx.AsyncClient(timeout=15) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    json={
                        "model": "llama-3.3-70b-versatile",
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_message},
                        ],
                        "temperature": 0.4,
                        "max_tokens": 512,
                    },
                )
            if resp.status_code == 200:
                text_out = resp.json()["choices"][0]["message"]["content"].strip()
                if text_out:
                    return {
                        "immediateSteps": _parse(text_out),
                        "doNotDo": ["Do not apply human medicines without vet advice", "Do not force-feed an unconscious animal"],
                        "whenToCallVet": "Contact the nearest vet or Karuna NGO if bleeding is heavy or breathing is labored.",
                        "estimatedWaitAdvice": "Keep the animal calm, shaded, and still until help arrives.",
                        "source": "groq",
                        "rawText": text_out,
                    }
        except Exception as e:
            print(f"Groq Sita failed: {e}")

    # 2. Gemini fallback
    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if gemini_key:
        try:
            async with _httpx.AsyncClient(timeout=15) as client:
                resp = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={gemini_key}",
                    json={
                        "contents": [{"parts": [{"text": f"{system_prompt}\n\n{user_message}"}]}],
                        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 512},
                    },
                )
            if resp.status_code == 200:
                text_out = (
                    resp.json().get("candidates", [{}])[0]
                    .get("content", {}).get("parts", [{}])[0]
                    .get("text", "").strip()
                )
                if text_out:
                    return {
                        "immediateSteps": _parse(text_out),
                        "doNotDo": ["Do not apply human medicines without vet advice", "Do not force-feed an unconscious animal"],
                        "whenToCallVet": "Contact the nearest vet or Karuna NGO if bleeding is heavy or breathing is labored.",
                        "estimatedWaitAdvice": "Keep the animal calm, shaded, and still until help arrives.",
                        "source": "gemini",
                        "rawText": text_out,
                    }
        except Exception as e:
            print(f"Gemini Sita failed: {e}")

    # 3. Species-specific structured fallback (always works offline)
    _FB = {
        "dog": {
            "steps": [
                "Approach slowly and calmly -- do not run or shout near the dog.",
                "Offer clean water in a shallow container and soft food if available.",
                "Gently clean visible wounds with diluted turmeric water or saline.",
                "Do not pull embedded objects -- stabilize and call a vet.",
                "Contact your nearest Karuna NGO for emergency dispatch.",
            ],
            "doNot": ["Do not force-feed", "Do not drag the injured limb", "Do not apply Dettol directly"],
        },
        "cat": {
            "steps": [
                "Wrap the cat gently in a soft towel to prevent scratching.",
                "Place in a dark, quiet box with air holes -- darkness calms cats.",
                "Do NOT use Dettol, Savlon, or Tea Tree oil -- toxic to cats.",
                "Offer water via syringe only; do not force-feed.",
                "Transport to the nearest vet clinic immediately.",
            ],
            "doNot": ["Do not use Dettol or Tea Tree oil", "Do not force-feed", "Do not leave unattended outdoors"],
        },
        "cow": {
            "steps": [
                "Keep the cow calm and seated (sternal recumbency) in a shaded area.",
                "Do NOT force the animal to stand on an injured limb.",
                "Offer fresh water and green fodder within neck reach.",
                "Apply D-Mag or Topicure spray to keep flies away from wounds.",
                "Call a large-animal vet or NGO with a hydraulic crane ambulance.",
            ],
            "doNot": ["Do not beat or force movement", "Do not apply harsh chemicals", "Do not leave without shade"],
        },
        "horse": {
            "steps": [
                "Keep the horse completely still -- running on a fracture is fatal.",
                "Support the injured limb gently without applying pressure to it.",
                "Call an equine vet immediately -- this is an emergency.",
                "For colic: walk slowly, do not let the horse roll.",
                "Stay with the horse and keep it calm.",
            ],
            "doNot": ["Do not allow running", "Do not splint yourself", "Do not leave unattended"],
        },
        "bird": {
            "steps": [
                "Place the bird in a dark cardboard box with air holes.",
                "Keep warm with a wrapped hot water bottle under half the box.",
                "Do NOT force water -- birds easily aspirate.",
                "Do NOT straighten a broken wing without vet guidance.",
                "Contact an avian vet or wildlife rescue immediately.",
            ],
            "doNot": ["Do not force-feed water", "Do not fix wing yourself", "Do not expose to bright light"],
        },
    }
    fb = _FB.get(species.lower(), _FB["dog"])
    return {
        "immediateSteps": fb["steps"],
        "doNotDo": fb["doNot"],
        "whenToCallVet": "Immediately if bleeding does not stop or breathing is labored.",
        "estimatedWaitAdvice": "Rest the animal in a shaded location and keep still.",
        "source": "fallback",
    }

@app.get("/api/ai/summary/{case_id}")
def case_summary_legacy(case_id: int, db: Session = Depends(get_db)):
    c = db.query(db_models.RescueCase).filter(db_models.RescueCase.id == case_id).first()
    if not c:
         raise HTTPException(status_code=404, detail="Case not found")
         
    return {
        "headline": f"{c.species.capitalize() if c.species else 'Animal'} Case #{c.id}",
        "summary": c.description or "Stray animal reported.",
        "urgencyNote": f"Triage level: {c.severity.upper() if c.severity else 'ROUTINE'}",
        "progressNote": f"Current status is: {c.status.upper()}",
        "recommendedNextStep": "Dispatch volunteer or coordinate clinic collection."
    }

if __name__ == "__main__":
    import uvicorn
    # Expose on port 8081 directly to act as full Spring Boot replacement!
    uvicorn.run("main:app", host="0.0.0.0", port=8081, reload=True)
