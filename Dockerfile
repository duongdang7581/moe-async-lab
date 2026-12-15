FROM python:3.13-slim
RUN pip install --no-cache-dir numpy
WORKDIR /app
COPY *.py ./
