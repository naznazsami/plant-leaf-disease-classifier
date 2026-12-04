# Container for the Gela website (used by Hugging Face Spaces, or any Docker host).
#   docker build -t gela .   &&   docker run -p 7860:7860 gela
FROM python:3.12-slim

# Hugging Face Spaces run the container as user 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
RUN chown user /home/user/app

RUN pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

COPY --chown=user src/ src/
COPY --chown=user website/ website/
COPY --chown=user models/best.pt models/labels.json models/
COPY --chown=user reports/metrics.json reports/confidence.json reports/
COPY --chown=user examples/ examples/

USER user
ENV HOST=0.0.0.0 PORT=7860 OMP_NUM_THREADS=2
EXPOSE 7860
CMD ["python", "website/server.py"]
