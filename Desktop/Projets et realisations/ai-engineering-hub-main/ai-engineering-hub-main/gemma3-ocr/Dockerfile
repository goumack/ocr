# Dockerfile for Flask OCR API with Ollama
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy app, template, and logo
COPY app_flask.py ./
COPY templates ./templates ./
COPY "accel logo.png" ./

# Expose port for OpenShift
EXPOSE 8080

CMD ["python", "app_flask.py"]
