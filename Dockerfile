# Container for Hugging Face Spaces (Docker SDK) or any Docker host. Listens on port 7860.
FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Rebuild the model inside the image so it matches this image's Python and package versions
# (src/tune.py is deterministic and takes under a minute).
RUN mkdir -p docs models && python src/tune.py
RUN useradd -m -u 1000 user && chown -R user /app
USER user
ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]