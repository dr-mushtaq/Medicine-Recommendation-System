"""
SQLAlchemy ORM models for database tables.
"""
from sqlalchemy import Column, String, Integer, Text, Boolean, DateTime, Float, ForeignKey, ARRAY
from sqlalchemy.dialects.postgresql import UUID
from datetime import datetime
import uuid
from app.core.database import Base

class User(Base):
    """User model."""
    __tablename__ = "users"

    user_id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class Disease(Base):
    """Disease model."""
    __tablename__ = "diseases"

    disease_id = Column(Integer, primary_key=True)
    disease_name = Column(String(255), unique=True, nullable=False, index=True)
    description = Column(Text)
    symptoms = Column(ARRAY(String), nullable=True)
    icd_code = Column(String(20))
    created_at = Column(DateTime, default=datetime.utcnow)

class Medicine(Base):
    """Medicine model."""
    __tablename__ = "medicines"

    medicine_id = Column(Integer, primary_key=True)
    medicine_name = Column(String(255), nullable=False)
    disease_id = Column(Integer, ForeignKey("diseases.disease_id", ondelete="CASCADE"))
    dosage_guidelines = Column(Text)
    side_effects = Column(Text)
    contraindications = Column(Text)
    fda_approved = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class SymptomDiseaseMapping(Base):
    """Symptom-Disease mapping model."""
    __tablename__ = "symptom_disease_mapping"

    mapping_id = Column(Integer, primary_key=True)
    symptom = Column(String(255), nullable=False)
    disease_id = Column(Integer, ForeignKey("diseases.disease_id", ondelete="CASCADE"))
    frequency = Column(Integer, default=1)
    confidence = Column(Float, default=0.5)
    created_at = Column(DateTime, default=datetime.utcnow)

class PredictionLog(Base):
    """Prediction logs model."""
    __tablename__ = "prediction_logs"

    log_id = Column(Integer, primary_key=True)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True)
    symptoms_input = Column(Text, nullable=False)
    predicted_disease = Column(String(255))
    recommended_medicines = Column(ARRAY(String))
    confidence_score = Column(Float)
    model_used = Column(String(50))
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
