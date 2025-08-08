FROM python:3.12
RUN apt-get update && apt-get install -y gcc g++ python3-dev libblas-dev liblapack-dev libatlas-base-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY seren_model ./seren_model
COPY app.py .
RUN pip install --no-cache-dir numpy==1.26.4 torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu safetensors==0.4.3 flask==3.0.3 huggingface_hub==0.23.0 transformers==4.41.0
EXPOSE 8000
CMD ["python", "app.py"]