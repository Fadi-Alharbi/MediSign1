# صورة تشغيل الخادم (مثلاً على Hugging Face Spaces)
FROM python:3.11-slim

WORKDIR /app

# مكتبات نظام يحتاجها OpenCV (يُستخدم في step1_extract.py فقط)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

# Hugging Face Spaces يستخدم المنفذ 7860
EXPOSE 7860
ENV PORT=7860

CMD ["python", "app.py"]
