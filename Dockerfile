FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Generate data + train model at build time (baked into image)
RUN python generate_sample_data.py && python train_model.py

# Create instance dir for SQLite
RUN mkdir -p instance

# HF Spaces expects port 7860
ENV HOST=0.0.0.0
ENV PORT=7860
EXPOSE 7860

CMD ["python", "app.py"]
