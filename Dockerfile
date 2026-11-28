FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
WORKDIR /work
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python3", "toy_gate.py"]
