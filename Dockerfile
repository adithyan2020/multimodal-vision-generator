FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir torch numpy Pillow pyyaml tqdm
COPY . .
ENV PYTHONPATH=/workspace/src
CMD ["python", "scripts/infer.py", "--synthetic", "--num-frames", "4"]
