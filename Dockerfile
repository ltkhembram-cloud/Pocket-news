FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN useradd -m -u 1000 user && \
    mkdir -p /tmp/tg_pdf_bot && \
    chown -R 1000:1000 /app /tmp/tg_pdf_bot && \
    chmod 777 /tmp/tg_pdf_bot

COPY --chown=1000:1000 requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=1000:1000 pdf_engine.py llm_agent.py main.py ./

USER 1000

ENTRYPOINT ["python", "main.py"]
