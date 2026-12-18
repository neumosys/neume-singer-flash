# Linux with an NVIDIA GPU. Mount /data to keep models, voices, projects and takes.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN for d in models jobs projects voices; do ln -s /data/$d /app/$d; done
VOLUME /data
ENV HOST=0.0.0.0 PORT=8766 PYTHONUNBUFFERED=1
EXPOSE 8766
CMD ["sh", "-c", "mkdir -p /data/models /data/jobs /data/projects /data/voices && exec python server.py"]
