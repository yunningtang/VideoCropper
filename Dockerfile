# Zoom Child Crop as a hosted web app (see docs/hosting.md).
FROM python:3.12-slim

# OpenCV (pulled in by the OCR package) needs these two system libraries
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY run.py .
COPY zoomcrop ./zoomcrop

# uploads, analyses, previews and settings live in /data: mount a volume there
ENV ZC_HOSTED=1 ZC_WORKSPACE=/data PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8756
CMD ["python", "run.py", "--hosted", "--port", "8756"]
