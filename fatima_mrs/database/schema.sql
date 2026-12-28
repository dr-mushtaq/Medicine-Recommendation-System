-- Create UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Users table
CREATE TABLE IF NOT EXISTS users (
  user_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  email VARCHAR(255) UNIQUE NOT NULL,
  password_hash VARCHAR(255) NOT NULL,
  created_at TIMESTAMP DEFAULT NOW(),
  updated_at TIMESTAMP DEFAULT NOW()
);

-- Diseases table
CREATE TABLE IF NOT EXISTS diseases (
  disease_id SERIAL PRIMARY KEY,
  disease_name VARCHAR(255) UNIQUE NOT NULL,
  description TEXT,
  symptoms TEXT[],
  icd_code VARCHAR(20),
  created_at TIMESTAMP DEFAULT NOW()
);

-- Medicines table
CREATE TABLE IF NOT EXISTS medicines (
  medicine_id SERIAL PRIMARY KEY,
  medicine_name VARCHAR(255) NOT NULL,
  disease_id INT REFERENCES diseases(disease_id) ON DELETE CASCADE,
  dosage_guidelines TEXT,
  side_effects TEXT,
  contraindications TEXT,
  fda_approved BOOLEAN DEFAULT FALSE,
  created_at TIMESTAMP DEFAULT NOW()
);

-- Symptom-Disease Mapping table
CREATE TABLE IF NOT EXISTS symptom_disease_mapping (
  mapping_id SERIAL PRIMARY KEY,
  symptom VARCHAR(255) NOT NULL,
  disease_id INT REFERENCES diseases(disease_id) ON DELETE CASCADE,
  frequency INT DEFAULT 1,
  confidence FLOAT DEFAULT 0.5,
  created_at TIMESTAMP DEFAULT NOW()
);

-- Prediction Logs table
CREATE TABLE IF NOT EXISTS prediction_logs (
  log_id SERIAL PRIMARY KEY,
  user_id UUID REFERENCES users(user_id) ON DELETE SET NULL,
  symptoms_input TEXT NOT NULL,
  predicted_disease VARCHAR(255),
  recommended_medicines TEXT[],
  confidence_score FLOAT,
  model_used VARCHAR(50),
  timestamp TIMESTAMP DEFAULT NOW()
);

-- Create indexes for better query performance
CREATE INDEX IF NOT EXISTS idx_users_email ON users(email);
CREATE INDEX IF NOT EXISTS idx_diseases_name ON diseases(disease_name);
CREATE INDEX IF NOT EXISTS idx_medicines_disease ON medicines(disease_id);
CREATE INDEX IF NOT EXISTS idx_symptom_disease_mapping ON symptom_disease_mapping(symptom, disease_id);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_user ON prediction_logs(user_id);
CREATE INDEX IF NOT EXISTS idx_prediction_logs_timestamp ON prediction_logs(timestamp);
