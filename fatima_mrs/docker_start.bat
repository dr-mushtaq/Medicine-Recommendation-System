@echo off
REM Docker startup and debug script for Windows

setlocal enabledelayedexpansion

echo.
echo ==========================================
echo Docker Startup ^& Debug Script
echo ==========================================
echo.

REM Check Docker is running
echo Checking Docker...
docker ps >nul 2>&1
if errorlevel 1 (
    echo X Docker is not running. Start Docker Desktop and try again.
    pause
    exit /b 1
)
echo √ Docker is running

REM Check docker-compose
echo Checking docker-compose...
docker-compose --version >nul 2>&1
if errorlevel 1 (
    echo X docker-compose not found
    pause
    exit /b 1
)
echo √ docker-compose found

REM Stop existing containers
echo Stopping existing containers...
docker-compose down --volumes 2>nul
echo √ Containers stopped

REM Build images
echo Building Docker images...
docker-compose build --no-cache
echo √ Images built

REM Start services
echo Starting services...
docker-compose up -d
echo √ Services started

REM Wait for databases
echo Waiting for databases to be ready (10 seconds)...
timeout /t 10 /nobreak

REM Check services
echo.
echo Service Status:
echo ==========================================

REM PostgreSQL
docker exec mrs_postgres pg_isready -U postgres >nul 2>&1
if errorlevel 1 (
    echo X PostgreSQL: Not responding
) else (
    echo √ PostgreSQL: Running
)

REM MongoDB
docker exec mrs_mongodb mongosh --eval "db.adminCommand('ping')" >nul 2>&1
if errorlevel 1 (
    echo X MongoDB: Not responding
) else (
    echo √ MongoDB: Running
)

REM Backend
echo Waiting for backend to start (10 seconds)...
timeout /t 10 /nobreak

docker exec mrs_backend curl -f http://localhost:8000/api/v1/health >nul 2>&1
if errorlevel 1 (
    echo X Backend: Not responding
    echo Backend logs:
    docker logs mrs_backend --tail 50
) else (
    echo √ Backend: Running (http://localhost:8000)
)

REM Frontend
docker ps -q -f name=mrs_frontend >nul 2>&1
if errorlevel 1 (
    echo X Frontend: Not running
    echo Frontend logs:
    docker logs mrs_frontend --tail 50
) else (
    echo √ Frontend: Running (http://localhost:8501)
)

echo.
echo ==========================================
echo Access URLs:
echo ==========================================
echo Frontend:    http://localhost:8501
echo Backend API: http://localhost:8000
echo API Docs:    http://localhost:8000/docs
echo.
echo View logs: docker-compose logs -f [service_name]
echo Stop services: docker-compose down
echo.
pause
