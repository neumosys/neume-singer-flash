# Neume Singer Flash on Linux with an NVIDIA GPU.
#   docker build -t neume-singer-flash .
#   docker run --gpus all -p 8766:8766 -v flash-data:/data neume-singer-flash
# Then open http://localhost:8766. Models are downloaded into /data on the first Sing; voices, projects and takes
# live there too, so they survive a new container. On a Mac, install with pip instead (see README): Docker cannot
# use the Apple GPU.
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libsndfile1 build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# Dependencies first, so editing the code does not reinstall them. Seed-VC is cloned at the commit setup_models.py names.
COPY requirements.txt setup_models.py ./
RUN pip install --no-cache-dir -r requirements.txt \
 && python -c "import setup_models as s, subprocess as p; p.run(['git','clone','--quiet',s.SEEDVC_URL,'seed-vc'],check=True); p.run(['git','-C','seed-vc','checkout','--quiet',s.SEEDVC_REV],check=True)" \
 && pip install --no-cache-dir -r seed-vc/requirements.txt

COPY . .

# Everything that should outlive the container goes to the /data volume.
RUN for d in models jobs projects voices; do ln -s /data/$d /app/$d; done \
 && ln -s /data/seed-vc-checkpoints /app/seed-vc/checkpoints
VOLUME /data
ENV HOST=0.0.0.0 PORT=8766 PYTHONUNBUFFERED=1
EXPOSE 8766
CMD ["sh", "-c", "mkdir -p /data/models /data/jobs /data/projects /data/voices /data/seed-vc-checkpoints && exec python server.py"]
