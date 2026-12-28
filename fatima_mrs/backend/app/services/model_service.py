"""
ML model training and inference module.
"""
import os
import pickle
import numpy as np
from typing import Tuple, Dict, List
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score
import pandas as pd
import xgboost as xgb
from app.core.config import settings

class ModelTrainer:
    """Train and manage ML models."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
        self.label_encoder = LabelEncoder()
        self.model = None
        self.model_path = settings.model_path
        os.makedirs(self.model_path, exist_ok=True)

    def prepare_training_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data from dataframe.

        Args:
            df: DataFrame with 'symptoms' and 'disease' columns

        Returns:
            Tuple of (X_vectorized, y_encoded)
        """
        X = self.vectorizer.fit_transform(df['symptoms'].astype(str))
        y = self.label_encoder.fit_transform(df['disease'])
        return X, y

    def train_xgboost_model(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """
        Train XGBoost model.

        Args:
            X_train: Training features
            y_train: Training labels

        Returns:
            Model and metrics
        """
        self.model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=7,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        )

        self.model.fit(X_train, y_train)

        # Predictions
        y_pred = self.model.predict(X_train)
        accuracy = accuracy_score(y_train, y_pred)
        f1 = f1_score(y_train, y_pred, average='weighted', zero_division=0)

        return {
            'accuracy': accuracy,
            'f1_score': f1,
            'model': self.model
        }

    def save_model(self, model_name: str = "xgboost_model.pkl"):
        """Save model to disk."""
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")

        model_file = os.path.join(self.model_path, model_name)
        with open(model_file, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'vectorizer': self.vectorizer,
                'label_encoder': self.label_encoder
            }, f)
        print(f"✓ Model saved to {model_file}")

    def load_model(self, model_name: str = "xgboost_model.pkl"):
        """Load model from disk."""
        model_file = os.path.join(self.model_path, model_name)

        if not os.path.exists(model_file):
            raise FileNotFoundError(f"Model file not found: {model_file}")

        with open(model_file, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.vectorizer = data['vectorizer']
            self.label_encoder = data['label_encoder']

        print(f"✓ Model loaded from {model_file}")

class ModelInference:
    """Perform inference with trained models."""

    def __init__(self):
        self.trainer = ModelTrainer()
        try:
            self.trainer.load_model()
        except FileNotFoundError:
            print("⚠️ No trained model found. Will use dummy model for testing.")
            self.trainer.model = None

    def predict_disease(self, symptoms: List[str]) -> Tuple[str, float]:
        """
        Predict disease from symptoms.

        Args:
            symptoms: List of symptoms

        Returns:
            Tuple of (predicted_disease, confidence)
        """
        if self.trainer.model is None:
            # Dummy prediction for testing
            symptom_disease_map = {
                'fever': 'Viral Fever',
                'cough': 'Common Cold',
                'headache': 'Migraine',
                'body pain': 'Viral Fever'
            }

            for symptom in symptoms:
                if symptom.lower() in symptom_disease_map:
                    return symptom_disease_map[symptom.lower()], 0.85

            return 'Common Cold', 0.7

        # Real prediction
        symptoms_text = ' '.join(symptoms)
        X = self.trainer.vectorizer.transform([symptoms_text])

        # Get prediction and probability
        prediction = self.trainer.model.predict(X)[0]
        proba = self.trainer.model.predict_proba(X)[0]
        confidence = float(np.max(proba))

        disease = self.trainer.label_encoder.inverse_transform([prediction])[0]

        return disease, confidence
