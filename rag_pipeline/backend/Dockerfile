FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

# 시스템 패키지 설치 (gcc 등 컴파일러 필요)
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY ./requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --upgrade pip -r /app/requirements.txt

COPY . /app/

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]