
# 1. Base image
FROM python:3.13-slim

# 2. Python environment settings
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 3. Set working directory
WORKDIR /app

# 4. Install Ghostscript for Camelot PDF extraction
RUN apt-get update && apt-get install -y ghostscript

# 5. Copy Python requirements
COPY requirements-docker.txt .

# 6. Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-docker.txt

# 7. Copy project files
COPY . .

# 8. Create application user and ChromaDB directory
RUN useradd --create-home appuser \
    && mkdir -p /app/vector_db /app/.cache/huggingface \
    && chown -R appuser:appuser /app

# 9. Switch to non-root user
USER appuser

# 10. Expose application ports
EXPOSE 8004 8501

# 11. Start FastAPI backend
CMD ["sh", "-c", "python main.py & streamlit run src/streamlit_app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true"]