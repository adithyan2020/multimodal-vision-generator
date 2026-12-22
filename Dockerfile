FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir torch numpy Pillow fastapi uvicorn pydantic pyyaml
COPY . .
ENV PYTHONPATH=/workspace/src
EXPOSE 8080
CMD ["uvicorn", "vision_gen.inference.server:app", "--host", "0.0.0.0", "--port", "8080"]
