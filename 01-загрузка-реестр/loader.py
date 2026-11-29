"""
Загрузка документов в MinIO и ведение реестра.

Скрипт берёт файлы PDF и DOCX из папки documents. Имя каждого файла
начинается с номера, например 01-отпуск.pdf, и этот номер становится doc_id.
Оригинал файла сохраняется в бакет rag в папку raw. Из PDF текст достаёт
библиотека PyMuPDF, а из DOCX библиотека python-docx. Извлечённый текст
сохраняется как .md в папку text того же бакета, чтобы дальше все документы
обрабатывались одинаково, независимо от формата. В конце скрипт записывает
реестр manifest.json, в котором для каждого документа указаны doc_id,
название, формат, пути к файлам и время загрузки.

Запуск:

docker compose exec py python /app/01-загрузка-реестр/loader.py
"""

import io
import json
import os
import time

import pymupdf                 
from docx import Document        
from minio import Minio

ENDPOINT = "minio:9000"          
LOGIN = "rag_admin"
PASSWORD = "rag_secret_2026"
BUCKET = "rag"
SOURCE_DIR = "/app/documents"    
RAW_PREFIX = "raw/"              
TEXT_PREFIX = "text/"            
FORMATS = (".md", ".pdf", ".docx")


def read_text(path):
    """Возвращает текст документа, способ чтения зависит от формата."""
    if path.endswith(".pdf"):
        with pymupdf.open(path) as pdf:
            return "\n\n".join(page.get_text() for page in pdf)
    if path.endswith(".docx"):
        paragraphs = Document(path).paragraphs
        return "\n\n".join(p.text for p in paragraphs if p.text.strip())
    with open(path, encoding="utf-8") as f:
        return f.read()


def parse_name(filename):
    """'03-remote-work.pdf' -> (3, 'remote work', '03-remote-work', '.pdf')."""
    stem, ext = os.path.splitext(filename)
    number, _, rest = stem.partition("-")
    if not number.isdigit():
        return None
    return int(number), rest.replace("-", " "), stem, ext


def main():
    client = Minio(ENDPOINT, access_key=LOGIN, secret_key=PASSWORD, secure=False)

    if not client.bucket_exists(BUCKET):
        client.make_bucket(BUCKET)
        print(f"Создан бакет {BUCKET}")

    registry = []
    for filename in sorted(os.listdir(SOURCE_DIR)):
        if not filename.endswith(FORMATS):
            continue
        parsed = parse_name(filename)
        if parsed is None:
            continue              
        doc_id, title, stem, ext = parsed
        local_path = os.path.join(SOURCE_DIR, filename)

        raw_object = RAW_PREFIX + filename
        client.fput_object(BUCKET, raw_object, local_path)

        text = read_text(local_path)
        payload = text.encode("utf-8")
        text_object = f"{TEXT_PREFIX}{stem}.md"
        client.put_object(BUCKET, text_object, io.BytesIO(payload), len(payload),
                          content_type="text/markdown")

        registry.append({
            "doc_id": doc_id,
            "title": title,
            "format": ext.lstrip("."),
            "raw_path": raw_object,
            "text_path": text_object,
            "chars": len(text),
            "uploaded": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        print(f"Документ {doc_id:02d} ({ext}) загружен, {len(text)} символов")

    manifest_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)
    print(f"Реестр записан: {len(registry)} документов -> {manifest_path}")


if __name__ == "__main__":
    main()
