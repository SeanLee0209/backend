# Use official Python slim image
FROM python:3.11-slim

# Allow statements and log messages to immediately appear in the Knative logs
ENV PYTHONUNBUFFERED True

# Set working directory
WORKDIR /app

# Copy requirements first for caching
COPY requirements.txt .

# Install dependencies
# CRITICAL: We add the extra-index-url to get the CPU version of PyTorch (Small)
# instead of the GPU version (Huge)
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Download NLTK data (Safety measure for TextBlob)
RUN python -m textblob.download_corpora

# Copy all files (This includes your 'my_emotion_model' folder automatically)
COPY . .

# Expose port 8080
EXPOSE 8080

# Start app with Gunicorn (Workers=1, Threads=8 is standard for Cloud Run)
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--threads", "8", "--timeout", "0", "main:app"]