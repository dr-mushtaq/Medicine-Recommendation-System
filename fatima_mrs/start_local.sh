#!/bin/bash
# Start medicine recommendation system locally (not Docker)
# Prerequisites: Python 3.10+, PostgreSQL, MongoDB

echo ""
echo "=========================================="
echo "Medicine Recommendation System - Local Start"
echo "=========================================="
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 not installed"
    exit 1
fi

# Check if PostgreSQL is running
if ! nc -z localhost 5432 2>/dev/null; then
    echo "WARNING: PostgreSQL might not be running on port 5432"
    echo "Start PostgreSQL manually before continuing"
    read -p "Press enter to continue..."
fi

# Check if MongoDB is running
if ! nc -z localhost 27017 2>/dev/null; then
    echo "WARNING: MongoDB might not be running on port 27017"
    echo "Start MongoDB manually before continuing"
    read -p "Press enter to continue..."
fi

# Create backend venv if not exists
if [ ! -d "backend/venv" ]; then
    echo "Creating backend virtual environment..."
    cd backend
    python3 -m venv venv
    cd ..
fi

# Create frontend venv if not exists
if [ ! -d "frontend/venv" ]; then
    echo "Creating frontend virtual environment..."
    cd frontend
    python3 -m venv venv
    cd ..
fi

# Install backend dependencies
echo "Installing backend dependencies..."
source backend/venv/bin/activate
cd backend
pip install -q -r requirements.txt
cd ..

# Seed database
echo "Seeding database..."
source backend/venv/bin/activate
python database/seed_data.py

echo ""
echo "=========================================="
echo "Services ready! Starting in new terminals..."
echo "=========================================="
echo ""

# Start backend
echo "Starting backend on http://localhost:8000"
source backend/venv/bin/activate
cd backend
uvicorn app.main:app --reload &
BACKEND_PID=$!
cd ..

sleep 3

# Start frontend
echo "Starting frontend on http://localhost:8501"
source frontend/venv/bin/activate
cd frontend
streamlit run app.py &
FRONTEND_PID=$!
cd ..

echo ""
echo "✓ Backend PID: $BACKEND_PID (http://localhost:8000)"
echo "✓ Frontend PID: $FRONTEND_PID (http://localhost:8501)"
echo "✓ API Docs: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop services"
echo ""

# Wait for processes
wait $BACKEND_PID $FRONTEND_PID
