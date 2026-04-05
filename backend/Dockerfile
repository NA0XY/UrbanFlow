FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY model_training ./model_training
COPY data_pipeline ./data_pipeline
COPY configs ./configs

EXPOSE 8000
