# Use an official Python runtime as a parent image
FROM python:3.9-slim

# Set the working directory in the container
WORKDIR /app

# Install system dependencies for OpenCV (even if processed on client, some libraries might need them)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy the current directory contents into the container at /app
COPY . /app

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Make port 7860 available to the world outside this container
# Hugging Face Spaces uses port 7860 by default
EXPOSE 7860

# Define environment variable for Flask
ENV FLASK_APP=app.py
ENV PORT=7860

# Run app.py when the container launches
CMD ["python", "app.py"]
