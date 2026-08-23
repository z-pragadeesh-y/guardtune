FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Force a portable (non-native) build of llama-cpp-python. Without this,
# it compiles with -march=native tuned for the BUILD machine's CPU, which
# can crash with an illegal instruction on Cloud Run's serving machines if
# they have different CPU features than the build machine.
ENV CMAKE_ARGS="-DGGML_NATIVE=OFF"

RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

ENV PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
