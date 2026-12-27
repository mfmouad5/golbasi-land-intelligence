FROM python:3.14.11-slim
WORKDIR /opt/golbasi
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 10001 golbasi
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt
COPY app/ app/
COPY src/ src/
COPY configs/ configs/
COPY evidence/ evidence/
COPY figures/ figures/
COPY host-start.sh ./
ENV PYTHONPATH=/opt/golbasi/app:/opt/golbasi/src \
    GOLBASI_ASSETS=/tmp/golbasi-runtime/assets \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GDAL_CACHEMAX=64
USER golbasi
CMD ["sh", "host-start.sh"]
