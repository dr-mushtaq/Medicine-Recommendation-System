"""
NLP pipeline for symptom processing and extraction.
"""
import re
from typing import List, Dict
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class NLPPipeline:
    """NLP pipeline for symptom extraction and processing."""

    def __init__(self):
        self.stop_words = set(stopwords.words('english'))

    def preprocess_symptoms(self, text: str) -> List[str]:
        """
        Preprocess symptom text.

        Args:
            text: Raw symptom text

        Returns:
            List of processed symptoms
        """
        # Convert to lowercase
        text = text.lower()

        # Remove special characters but keep spaces
        text = re.sub(r'[^a-z\s]', '', text)

        # Tokenize
        tokens = word_tokenize(text)

        # Remove stopwords and single characters
        symptoms = [token for token in tokens
                   if token not in self.stop_words and len(token) > 2]

        return symptoms

    def extract_symptoms(self, text: str, known_symptoms: List[str]) -> List[str]:
        """
        Extract known symptoms from text.

        Args:
            text: Input text
            known_symptoms: List of known symptoms from database

        Returns:
            List of identified symptoms
        """
        text_lower = text.lower()
        identified = []

        # Sort by length (longest first) to match multi-word symptoms first
        sorted_symptoms = sorted(set(known_symptoms), key=lambda x: len(x), reverse=True)

        for symptom in sorted_symptoms:
            symptom_lower = symptom.lower()
            # Direct substring match (handles multi-word symptoms)
            if symptom_lower in text_lower:
                identified.append(symptom_lower)

        return list(set(identified))  # Remove duplicates

    def normalize_symptoms(self, symptoms: List[str]) -> List[str]:
        """Normalize symptom names."""
        symptom_mapping = {
            'fever': ['high temperature', 'temp', 'hot'],
            'cough': ['coughing', 'chronic cough'],
            'headache': ['head pain', 'migraine'],
            'runny nose': ['nasal discharge', 'rhinorrhea'],
            'sore throat': ['throat pain', 'pharyngitis'],
            'body pain': ['body ache', 'myalgia'],
        }

        normalized = []
        for symptom in symptoms:
            symptom_lower = symptom.lower()
            matched = False
            for key, variants in symptom_mapping.items():
                if symptom_lower in variants or symptom_lower == key:
                    normalized.append(key)
                    matched = True
                    break
            if not matched:
                normalized.append(symptom_lower)

        return list(set(normalized))  # Remove duplicates
