@echo off
REM Start medicine recommendation system locally (not Docker)
REM Prerequisites: Python 3.10+, PostgreSQL, MongoDB

echo.
echo ==========================================
echo Medicine Recommendation System - Local Start
echo ==========================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not installed or not in PATH
    pause
    exit /b 1
)

REM Check if PostgreSQL is running
echo Checking PostgreSQL...
netstat -an | find "5432" >nul 2>&1
if errorlevel 1 (
    echo WARNING: PostgreSQL might not be running on port 5432
    echo Start PostgreSQL manually before continuing
    pause
)

REM Check if MongoDB is running
echo Checking MongoDB...
netstat -an | find "27017" >nul 2>&1
if errorlevel 1 (
    echo WARNING: MongoDB might not be running on port 27017
    echo Start MongoDB manually before continuing
    pause
)

REM Create backend venv if not exists
if not exist "backend\venv" (
    echo Creating backend virtual environment...
    cd backend
    python -m venv venv
    cd ..
)

REM Create frontend venv if not exists
if not exist "frontend\venv" (
    echo Creating frontend virtual environment...
    cd frontend
    python -m venv venv
    cd ..
)

REM Activate backend venv and install dependencies
echo Installing backend dependencies...
call backend\venv\Scripts\activate.bat
cd backend
pip install -q -r requirements.txt
cd ..

REM Seed database
echo Seeding database...
call backend\venv\Scripts\activate.bat
python database\seed_data.py

echo.
echo ==========================================
echo Services ready! Opening terminals...
echo ==========================================
echo.

REM Start backend in new window
echo Starting backend on http://localhost:8000
start cmd /k "cd backend && venv\Scripts\activate.bat && uvicorn app.main:app --reload"

REM Wait for backend to start
timeout /t 3 /nobreak

REM Activate frontend venv and start
echo Starting frontend on http://localhost:8501
start cmd /k "cd frontend && venv\Scripts\activate.bat && streamlit run app.py"

echo.
echo ✓ Backend and Frontend started in new windows
echo ✓ Frontend: http://localhost:8501
echo ✓ API Docs: http://localhost:8000/docs
echo.
pause
