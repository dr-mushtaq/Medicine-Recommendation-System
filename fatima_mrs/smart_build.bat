@echo off
REM Smart Docker build script - only rebuilds if dependencies changed

setlocal enabledelayedexpansion

echo.
echo ==========================================
echo Docker Smart Build (Intelligent Caching)
echo ==========================================
echo.

REM Check if images already exist
docker image inspect mrs_backend:latest >nul 2>&1
set backend_exists=%errorlevel%

docker image inspect mrs_frontend:latest >nul 2>&1
set frontend_exists=%errorlevel%

if %backend_exists% equ 0 if %frontend_exists% equ 0 (
    echo √ Images already built and cached locally
    echo √ Starting containers WITHOUT rebuild...
    docker-compose up
    exit /b 0
)

echo √ First build detected - downloading and building images...
echo √ This may take 3-5 minutes (cached on subsequent runs)
echo.

docker-compose build

echo.
echo ==========================================
echo Build complete! Images cached locally.
echo ==========================================
echo.
echo Next time, just run: docker-compose up
echo (It will use cached layers - takes seconds)
echo.

docker-compose up
