# The pipeline (main.py), the analysis (analysis.py) and the tools in one image; how to build and run it is in the
# README ("Running in Docker"). config, secret, data and videos are not in the image: they are mounted.
FROM python:3.12-slim-bookworm

# ffmpeg and ffprobe: videos. libgl1, libglib2.0-0: OpenCV. poppler-utils: EPS figures. libnss3, libexpat1 and the
# fonts: figure images (kaleido). git: figures that read the history of mapping.csv.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg fonts-open-sans git libexpat1 libgl1 libglib2.0-0 libnss3 poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /usr/local/bin/uv

WORKDIR /app

# cpu, or cu129 for NVIDIA GPUs: there is no GPU to detect while the image is built
ARG TORCH_BACKEND=cpu
COPY pyproject.toml ./
RUN uv pip install --system --no-cache --torch-backend "${TORCH_BACKEND}" -r pyproject.toml

COPY . .

# main.py's own updates of pytubefix and yt-dlp ("update_package") go into the same Python
ENV UV_SYSTEM_PYTHON=1

CMD ["python", "main.py"]
