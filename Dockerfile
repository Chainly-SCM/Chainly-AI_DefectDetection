FROM python:3.10-slim

WORKDIR /Deployment

# Upgrade pip
RUN python -m pip install --upgrade pip

# Copy requirements first (for Docker caching)
COPY pipeline/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy app
COPY . .

WORKDIR /Deployment/pipeline

# Expose port
EXPOSE 8000

# Run the FastAPI app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
