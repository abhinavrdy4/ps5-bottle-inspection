FROM python:3.12-bookworm AS runtime
WORKDIR /app
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.0 && \
    pip install --no-cache-dir --no-deps executorch==1.5.1 && \
    pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3 pillow==11.3.0 flask==3.1.2
FROM runtime AS inspector
RUN pip install --no-cache-dir av==15.1.0 scikit-learn==1.6.1
COPY . .
CMD ["python", "app.py", "serve"]
