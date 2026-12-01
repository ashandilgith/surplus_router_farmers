# One image, three entrypoints on Google Cloud Run:
#   web:      (default CMD)
#   channels: --command uvicorn --args channels.api:app,--host,0.0.0.0,--port,8080
#   jobs:     Cloud Run jobs:  python -m channels.push_alerts  (weekly)
#                              python -m channels.run_router   (daily 04:00 Asia/Manila)
FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt psycopg2-binary
COPY . .
RUN python -m ml.train
CMD streamlit run app.py --server.port $PORT --server.address 0.0.0.0
