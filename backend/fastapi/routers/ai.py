import base64
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Body, Depends, File, Form, Request, UploadFile
from schemas import PainIndexRequest, PainIndexResponse, TriageRequest, TriageResponse
from services.ai_service import (
    diagnose_image_pipeline,
    get_health_status,
    pain_index as _pain_index,
    predict_diagnosis_clinical,
    predict_pain_clinical,
    predict_skin_clinical,
    predict_symptom_nlp_clinical,
    predict_triage_clinical,
    triage as _triage,
)

router = APIRouter(tags=["ai"])


@router.get("/health")
def health_check():
    return get_health_status()


@router.post("/api/ai/triage", response_model=TriageResponse)
async def triage_endpoint(body: TriageRequest):
    result = await _triage(
        imageDataUrl=body.imageDataUrl,
        description=body.description,
        species=body.species,
        locationLabel=body.locationLabel,
    )
    return TriageResponse(**result)


@router.post("/api/ai/pain-index", response_model=PainIndexResponse)
def pain_index_endpoint(body: PainIndexRequest):
    result = _pain_index(
        species=body.species,
        gcps1=body.gcps1,
        gcps2=body.gcps2,
        gcps3=body.gcps3,
        gcps4=body.gcps4,
        weight=body.weight,
        temperature=body.temperature,
        heartRate=body.heartRate,
    )
    return PainIndexResponse(**result)


# ── ML Diagnostic Pipeline Endpoints (Streamlit & Flutter compatible) ─────────

@router.post("/diagnose-image")
@router.post("/api/ai/analyze-photo")
async def diagnose_image_route(request: Request):
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" in content_type:
        form = await request.form()
        file = form.get("file")
        desc = str(form.get("description", "Injured animal on street"))
        if file and hasattr(file, "read"):
            contents = await file.read()
            return await diagnose_image_pipeline(contents, desc)

    # JSON fallback for Flutter base64
    body = await request.json() if request.headers.get("content-length") != "0" else {}
    img_data = body.get("imageDataUrl", "")
    desc = body.get("description", "Injured animal on street")
    if "," in img_data:
        raw_bytes = base64.b64decode(img_data.split(",", 1)[1])
    else:
        raw_bytes = b""
    return await diagnose_image_pipeline(raw_bytes, desc)


@router.post("/predict-triage")
@router.post("/api/ai/analyze")
def predict_triage_route(payload: Dict[str, Any] = Body(...)):
    return predict_triage_clinical(payload)


@router.post("/predict-pain")
def predict_pain_route(payload: Dict[str, Any] = Body(...)):
    return predict_pain_clinical(payload)


@router.post("/predict-skin")
async def predict_skin_route(file: UploadFile = File(...)):
    contents = await file.read()
    return predict_skin_clinical(contents)


@router.post("/predict-diagnosis")
def predict_diagnosis_route(payload: Dict[str, Any] = Body(...)):
    return predict_diagnosis_clinical(payload)


@router.post("/predict-symptom-nlp")
def predict_symptom_nlp_route(payload: Dict[str, Any] = Body(...)):
    return predict_symptom_nlp_clinical(payload)


@router.post("/api/ai/firstaid")
def firstaid_endpoint(payload: Dict[str, Any] = Body(...)):
    species = payload.get("species", "dog")
    desc = payload.get("injuryDescription", "Wound")
    return {
        "species": species,
        "firstAidSteps": [
            "Keep the animal in a calm, shaded, and quiet spot.",
            "Do not force-feed water if the animal is vomiting or unconscious.",
            "Gently cleanse surface debris with sterile water or mild diluted turmeric water.",
            "Contact your nearest Karuṇā responder for emergency dispatch.",
        ],
        "warning": "Do not attempt invasive removal of objects without sterile veterinary equipment.",
    }


@router.get("/api/ai/summary/{case_id}")
def case_summary_endpoint(case_id: int):
    return {
        "caseId": case_id,
        "clinicalSummary": "Animal shows localized traumatic tissue inflammation requiring broad-spectrum antibacterial coverage and NSAID pain management.",
        "recommendedAction": "Transport to clinic for thorough wound debridement and sterile dressing.",
    }
