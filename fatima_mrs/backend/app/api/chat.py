"""
Chat API endpoint for conversational interaction.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.schemas.schemas import ChatMessage, ChatResponse, DiseaseWithMedicines, MedicineRecommendation
from app.services.nlp_pipeline import NLPPipeline
from app.services.recommendation_service import RecommendationService
from app.models.orm_models import PredictionLog

router = APIRouter(prefix="/api/v1", tags=["chat"])

nlp_pipeline = NLPPipeline()

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    chat_message: ChatMessage,
    db: Session = Depends(get_db)
):
    """
    Chat endpoint for conversational symptom analysis.

    Args:
        chat_message: User message
        db: Database session

    Returns:
        Chat response with predictions and conversational text
    """
    try:
        if not chat_message.message or len(chat_message.message.strip()) == 0:
            raise HTTPException(
                status_code=400,
                detail="Message cannot be empty"
            )

        # Extract symptoms from message
        all_symptoms = RecommendationService.get_all_symptoms(db)
        extracted_symptoms = nlp_pipeline.extract_symptoms(
            chat_message.message,
            all_symptoms
        )
        normalized_symptoms = nlp_pipeline.normalize_symptoms(extracted_symptoms)

        if not normalized_symptoms:
            conversational_response = (
                "I couldn't identify specific symptoms from your message. "
                "Please mention symptoms like: fever, cough, headache, body pain, etc."
            )
            return ChatResponse(
                predictions=None,
                conversational_response=conversational_response
            )

        # Find ALL diseases matching symptoms from database
        diseases_with_confidence = RecommendationService.find_diseases_by_symptoms(db, normalized_symptoms)

        if not diseases_with_confidence:
            conversational_response = (
                "I couldn't find matching diseases for your symptoms. "
                "Please consult a healthcare professional."
            )
            return ChatResponse(
                predictions=None,
                conversational_response=conversational_response
            )

        # Get medicines for ALL diseases (top 3)
        predictions = []
        for disease_name, confidence in diseases_with_confidence[:3]:
            medicines_data = RecommendationService.get_medicines_for_disease(db, disease_name)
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

            predictions.append(DiseaseWithMedicines(
                disease_name=disease_name,
                confidence_score=round(confidence, 3),
                medicines=medicines
            ))

        # Generate conversational response listing all conditions with medicines
        conditions_text = []
        for pred in predictions:
            medicine_names = ', '.join([m.medicine_name for m in pred.medicines[:2]]) if pred.medicines else "None found"
            conditions_text.append(f"• {pred.disease_name} ({pred.confidence_score:.0%}) - Medicines: {medicine_names}")

        conversational_response = (
            f"Based on your symptoms ({', '.join(normalized_symptoms)}), possible conditions include:\n\n"
            + "\n".join(conditions_text) +
            f"\n\n⚠️ Please consult a doctor before taking any medicine."
        )

        # Log prediction
        log = PredictionLog(
            user_id=chat_message.user_id,
            symptoms_input=chat_message.message,
            predicted_disease=predictions[0].disease_name if predictions else "Unknown",
            recommended_medicines=[m.medicine_name for pred in predictions for m in pred.medicines],
            confidence_score=predictions[0].confidence_score if predictions else 0,
            model_used="database_mapping"
        )
        db.add(log)
        db.commit()

        return ChatResponse(
            predictions=predictions,
            conversational_response=conversational_response
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing chat: {str(e)}"
        )
