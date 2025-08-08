# Use an official, slim Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install the Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the main application code and the ingestion logic into the container
# This is the corrected line to include both files
COPY main.py ingest.py .

# Expose the port the app runs on. Cloud Run expects 8080 by default.
EXPOSE 8080

# Command to run the FastAPI application using uvicorn
# The host 0.0.0.0 makes the app accessible from outside the container.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
