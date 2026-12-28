"""
Pydantic schemas for request/response validation.
"""
from pydantic import BaseModel, EmailStr, Field
from typing import List, Optional
from uuid import UUID
from datetime import datetime

class UserRegister(BaseModel):
    """User registration schema."""
    email: EmailStr
    password: str = Field(..., min_length=8)

class UserLogin(BaseModel):
    """User login schema."""
    email: EmailStr
    password: str

class TokenResponse(BaseModel):
    """JWT token response schema."""
    access_token: str
    token_type: str = "bearer"

class SymptomInput(BaseModel):
    """Symptom prediction input schema."""
    symptoms: List[str] = Field(..., min_items=1, description="List of symptoms")
    age: Optional[int] = Field(None, ge=0, le=150)
    gender: Optional[str] = None

class MedicineRecommendation(BaseModel):
    """Medicine recommendation item."""
    medicine_id: int
    medicine_name: str
    dosage_guidelines: Optional[str]
    side_effects: Optional[str]
    fda_approved: bool

class PredictionResponse(BaseModel):
    """Prediction response schema."""
    predicted_disease: str
    confidence_score: float
    medicines: List[MedicineRecommendation]
    disclaimer: str = "⚠️ This is educational information only. Please consult a licensed physician before taking any medicine."
    model_used: str

class ChatMessage(BaseModel):
    """Chat message schema."""
    user_id: Optional[UUID] = None
    message: str
    timestamp: Optional[datetime] = None

class DiseaseWithMedicines(BaseModel):
    """Disease with recommended medicines."""
    disease_name: str
    confidence_score: float
    medicines: List[MedicineRecommendation]

class ChatResponse(BaseModel):
    """Chat response schema."""
    predictions: Optional[List[DiseaseWithMedicines]] = None
    conversational_response: str
