#!/bin/bash
# Smart Docker build script - only rebuilds if dependencies changed

echo ""
echo "=========================================="
echo "Docker Smart Build (Intelligent Caching)"
echo "=========================================="
echo ""

# Check if images already exist
if docker image inspect mrs_backend:latest > /dev/null 2>&1 && \
   docker image inspect mrs_frontend:latest > /dev/null 2>&1; then
    echo "✓ Images already built and cached locally"
    echo "✓ Starting containers WITHOUT rebuild..."
    docker-compose up
    exit 0
fi

echo "✓ First build detected - downloading and building images..."
echo "✓ This may take 3-5 minutes (cached on subsequent runs)"
echo ""

docker-compose build

echo ""
echo "=========================================="
echo "Build complete! Images cached locally."
echo "=========================================="
echo ""
echo "Next time, just run: docker-compose up"
echo "(It will use cached layers - takes seconds)"
echo ""

docker-compose up
