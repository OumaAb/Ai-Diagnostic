FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Bibliothèques système nécessaires à grad-cam (OpenCV)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Dépendances Python (couche mise en cache tant que requirements.txt ne change pas)
COPY requirements.txt .
RUN pip install -r requirements.txt

# Code de l'application et modèle
COPY app.py gradcam_utils.py model_utils.py config.json ./
COPY best_model.pt ./

# Utilisateur non administrateur
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 7860
CMD ["python", "app.py"]