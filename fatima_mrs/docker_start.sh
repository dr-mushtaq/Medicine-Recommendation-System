#!/bin/bash
# Docker debugging and startup script

set -e

echo "=========================================="
echo "Docker Startup & Debug Script"
echo "=========================================="
echo ""

# Function to print status
print_status() {
    echo "✓ $1"
}

print_error() {
    echo "✗ $1"
}

# Check Docker is running
echo "Checking Docker..."
if ! docker ps > /dev/null 2>&1; then
    print_error "Docker is not running. Start Docker Desktop and try again."
    exit 1
fi
print_status "Docker is running"

# Check docker-compose
echo "Checking docker-compose..."
if ! command -v docker-compose &> /dev/null; then
    print_error "docker-compose not found"
    exit 1
fi
print_status "docker-compose found"

# Stop existing containers
echo "Stopping existing containers..."
docker-compose down --volumes 2>/dev/null || true
print_status "Containers stopped"

# Build images
echo "Building Docker images..."
docker-compose build --no-cache
print_status "Images built"

# Start services
echo "Starting services..."
docker-compose up -d
print_status "Services started"

# Wait for databases
echo "Waiting for databases to be ready..."
sleep 10

# Check services
echo ""
echo "Service Status:"
echo "=========================================="

# PostgreSQL
if docker exec mrs_postgres pg_isready -U postgres > /dev/null 2>&1; then
    print_status "PostgreSQL: Running"
else
    print_error "PostgreSQL: Not responding"
fi

# MongoDB
if docker exec mrs_mongodb mongosh --eval "db.adminCommand('ping')" > /dev/null 2>&1; then
    print_status "MongoDB: Running"
else
    print_error "MongoDB: Not responding"
fi

# Backend
echo "Waiting for backend to start..."
sleep 10
if docker exec mrs_backend curl -f http://localhost:8000/api/v1/health > /dev/null 2>&1; then
    print_status "Backend: Running (http://localhost:8000)"
else
    print_error "Backend: Not responding"
    echo "Backend logs:"
    docker logs mrs_backend --tail 50
fi

# Frontend
if [ "$(docker ps -q -f name=mrs_frontend)" ]; then
    print_status "Frontend: Running (http://localhost:8501)"
else
    print_error "Frontend: Not running"
    echo "Frontend logs:"
    docker logs mrs_frontend --tail 50
fi

echo ""
echo "=========================================="
echo "Access URLs:"
echo "=========================================="
echo "Frontend:   http://localhost:8501"
echo "Backend API: http://localhost:8000"
echo "API Docs:   http://localhost:8000/docs"
echo ""
echo "View logs: docker-compose logs -f [service_name]"
echo "Stop services: docker-compose down"
echo ""
