"""
Additional test utilities and fixtures.
"""
import pytest
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.core.database import Base

@pytest.fixture(scope="session")
def test_db_engine():
    """Create test database engine."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    return engine

@pytest.fixture
def test_db_session(test_db_engine):
    """Create test database session."""
    TestingSessionLocal = sessionmaker(bind=test_db_engine)
    session = TestingSessionLocal()
    yield session
    session.close()

@pytest.fixture
def sample_symptoms_data():
    """Sample symptoms data for testing."""
    return pd.DataFrame({
        'symptoms': [
            'fever headache body pain',
            'fever cough fatigue',
            'cough runny nose sneezing',
            'headache nausea vomiting',
            'shortness of breath wheezing'
        ],
        'disease': [
            'Viral Fever',
            'Flu',
            'Common Cold',
            'Migraine',
            'Asthma'
        ]
    })

@pytest.fixture
def known_symptoms_list():
    """List of known symptoms for testing."""
    return [
        "fever", "cough", "runny nose", "sore throat",
        "headache", "body pain", "fatigue", "nausea",
        "vomiting", "shortness of breath", "wheezing"
    ]
