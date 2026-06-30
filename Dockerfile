# Gunakan Python 3.12 slim image (ringan)
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Copy requirements pertama (biar docker cache dependency layer)
COPY requirements.txt .

# Install dependency
RUN pip install --no-cache-dir -r requirements.txt

# Copy semua file project
COPY . .

# Expose port yang dipake FastAPI
EXPOSE 8000

# Jalankan server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
