# Quick Reference: Docker Commands

## ✅ First Time (Downloads & Caches Everything)
```bash
docker-compose build
docker-compose up
```
**Duration:** 3-5 minutes (one-time)

## ✅ Subsequent Times (Uses Cache - <15 seconds)
```bash
docker-compose up
```
**Duration:** 10-15 seconds (reuses all cached layers)

## ✅ Code Changed (App code, not dependencies)
```bash
docker-compose up
```
**Duration:** 10-15 seconds (skips pip install)

## ✅ Dependencies Changed (requirements.txt modified)
```bash
docker-compose build
docker-compose up
```
**Duration:** 1-2 minutes (rebuilds pip layers)

## ✅ Complete Fresh Start
```bash
docker-compose down -v
docker-compose build --no-cache
docker-compose up
```
**Duration:** 3-5 minutes (full rebuild)

## 🚫 WRONG - Do NOT use these:
```bash
# ❌ This rebuilds EVERY TIME
docker-compose up --build

# ❌ This removes cached images
docker system prune -a
```

## 📊 What Gets Cached

| Item | Cached | Speed |
|------|--------|-------|
| Base Python image | ✅ Yes | 2 min (1st) |
| System packages | ✅ Yes | 30 sec (1st) |
| Python packages | ✅ Yes | 1-2 min (1st) |
| App code | ✅ Yes | Reused |
| Database data | ✅ Yes | Persisted |

## 🔍 Check Cache Status
```bash
# See all Docker images (cached locally)
docker image ls

# See build history
docker history mrs_backend:latest
```

## 🧹 Clean Up (Keep Main Images)
```bash
# Remove dangling images only
docker image prune -f

# Keep working images, remove intermediate layers
docker builder prune
```
