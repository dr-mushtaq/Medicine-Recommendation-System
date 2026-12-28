"""
Recommendation service to fetch medicines and provide recommendations.
"""
from typing import List, Dict, Tuple
from sqlalchemy.orm import Session
from app.models.orm_models import Disease, Medicine, SymptomDiseaseMapping

class RecommendationService:
    """Service for medicine recommendations."""

    @staticmethod
    def find_diseases_by_symptoms(db: Session, symptoms: List[str]) -> List[Tuple[str, float]]:
        """
        Find diseases matching symptoms with confidence scores.

        Args:
            db: Database session
            symptoms: List of symptoms

        Returns:
            List of (disease_name, confidence_score) tuples, sorted by confidence
        """
        disease_scores = {}

        for symptom in symptoms:
            # Find all diseases for this symptom
            mappings = db.query(SymptomDiseaseMapping).join(
                Disease, SymptomDiseaseMapping.disease_id == Disease.disease_id
            ).filter(
                SymptomDiseaseMapping.symptom.ilike(f"%{symptom}%")
            ).all()

            for mapping in mappings:
                disease_name = db.query(Disease).filter(
                    Disease.disease_id == mapping.disease_id
                ).first().disease_name

                if disease_name not in disease_scores:
                    disease_scores[disease_name] = []
                disease_scores[disease_name].append(mapping.confidence)

        # Calculate average confidence for each disease
        result = []
        for disease_name, confidences in disease_scores.items():
            avg_confidence = sum(confidences) / len(confidences)
            result.append((disease_name, avg_confidence))

        # Sort by confidence (highest first)
        result.sort(key=lambda x: x[1], reverse=True)

        return result

    @staticmethod
    def get_medicines_for_disease(db: Session, disease_name: str) -> List[Dict]:
        """
        Get medicines for a specific disease (deduplicated).

        Args:
            db: Database session
            disease_name: Name of disease

        Returns:
            List of unique medicines
        """
        disease = db.query(Disease).filter(
            Disease.disease_name.ilike(f"%{disease_name}%")
        ).first()

        if not disease:
            return []

        medicines = db.query(Medicine).filter(
            Medicine.disease_id == disease.disease_id
        ).all()

        # Deduplicate by medicine name
        seen = set()
        result = []
        for m in medicines:
            if m.medicine_name not in seen:
                seen.add(m.medicine_name)
                result.append({
                    "medicine_id": m.medicine_id,
                    "medicine_name": m.medicine_name,
                    "dosage_guidelines": m.dosage_guidelines,
                    "side_effects": m.side_effects,
                    "fda_approved": m.fda_approved
                })

        return result

    @staticmethod
    def get_confidence_for_symptom_disease(
        db: Session, symptom: str, disease_name: str
    ) -> float:
        """Get confidence score for symptom-disease mapping."""
        mapping = db.query(SymptomDiseaseMapping).join(
            Disease, SymptomDiseaseMapping.disease_id == Disease.disease_id
        ).filter(
            SymptomDiseaseMapping.symptom.ilike(f"%{symptom}%"),
            Disease.disease_name.ilike(f"%{disease_name}%")
        ).first()

        return mapping.confidence if mapping else 0.5

    @staticmethod
    def get_all_symptoms(db: Session) -> List[str]:
        """Get all symptoms from database."""
        symptoms = db.query(SymptomDiseaseMapping.symptom).distinct().all()
        return [s[0] for s in symptoms]

