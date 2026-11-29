FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

# pinned, tested versions (requirements.lock was verified in a clean virtualenv on Python 3.12)
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

COPY src ./src
RUN mkdir -p models && python -m src.train \
 && useradd --create-home app && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
