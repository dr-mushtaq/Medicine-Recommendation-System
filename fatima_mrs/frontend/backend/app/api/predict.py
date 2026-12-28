"""
Prediction API endpoint.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.schemas.schemas import SymptomInput, PredictionResponse, MedicineRecommendation
from app.services.nlp_pipeline import NLPPipeline
from app.services.model_service import ModelInference
from app.services.recommendation_service import RecommendationService
from app.models.orm_models import PredictionLog
from app.core.config import settings
from datetime import datetime

router = APIRouter(prefix="/api/v1", tags=["predictions"])

nlp_pipeline = NLPPipeline()
model_inference = ModelInference()

@router.post("/predict", response_model=PredictionResponse)
async def predict_disease(
    symptom_input: SymptomInput,
    db: Session = Depends(get_db)
):
    """
    Predict disease from symptoms.

    Args:
        symptom_input: Symptom input with list of symptoms
        db: Database session

    Returns:
        Prediction with recommended medicines
    """
    try:
        # Get all known symptoms from database
        all_symptoms = RecommendationService.get_all_symptoms(db)

        # Extract known symptoms from input
        extracted_symptoms = nlp_pipeline.extract_symptoms(
            ' '.join(symptom_input.symptoms),
            all_symptoms
        )

        # Normalize symptoms
        normalized_symptoms = nlp_pipeline.normalize_symptoms(extracted_symptoms)

        if not normalized_symptoms:
            raise HTTPException(
                status_code=400,
                detail="No valid symptoms detected. Please provide symptoms like fever, cough, headache, etc."
            )

        # Predict disease
        predicted_disease, confidence = model_inference.predict_disease(normalized_symptoms)

        if confidence < settings.confidence_threshold:
            raise HTTPException(
                status_code=400,
                detail="Confidence score too low. Could not reliably predict disease."
            )

        # Get medicines for predicted disease
        medicines_data = RecommendationService.get_medicines_for_disease(db, predicted_disease)

        medicines = [
            MedicineRecommendation(
                medicine_id=m['medicine_id'],
                medicine_name=m['medicine_name'],
                dosage_guidelines=m['dosage_guidelines'],
                side_effects=m['side_effects'],
                fda_approved=m['fda_approved']
            )
            for m in medicines_data
        ]

        # Log prediction
        medicine_names = [m.medicine_name for m in medicines]
        log = PredictionLog(
            symptoms_input=' '.join(symptom_input.symptoms),
            predicted_disease=predicted_disease,
            recommended_medicines=medicine_names,
            confidence_score=confidence,
            model_used="xgboost"
        )
        db.add(log)
        db.commit()

        return PredictionResponse(
            predicted_disease=predicted_disease,
            confidence_score=round(confidence, 3),
            medicines=medicines,
            model_used="xgboost"
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

@router.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": "medicine-recommendation-api"
    }
