"""
Подсчёт BM25 без скачивания моделей.

Сначала BM25 считала библиотека fastembed, но она скачивает свои файлы
с huggingface.co, который у меня не открывался. Поэтому BM25 считается здесь.
Текст разбивается на слова, из них убираются короткие и служебные слова,
а русский стеммер убирает окончания, чтобы, например, «отпуска» и «отпуском»
считались одним словом. Для каждого слова считается вес по формуле BM25,
а вес IDF, то есть насколько слово редкое во всей коллекции, считает сам Qdrant.
Файл используется в chunk_embed.py для чанков и в retrieve.py для вопроса,
поэтому слова в обоих местах обрабатываются одинаково.
"""

import re
import zlib
from collections import Counter

import snowballstemmer

K1 = 1.2     
B = 0.75      

STEMMER = snowballstemmer.stemmer("russian")   
STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то", "все",
    "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за", "бы", "по",
    "только", "ее", "мне", "было", "вот", "от", "меня", "еще", "нет", "о", "из", "ему",
    "или", "ни", "быть", "был", "до", "для", "при", "если", "этот", "этого", "это",
    "который", "которые", "также", "либо", "иных", "иные", "иными", "настоящего",
    "настоящим", "настоящей", "статьи", "статьей", "часть", "части",
}


def tokens(text):
    """Слова текста в нормальной форме (без стоп-слов и коротких слов)."""
    words = re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е"))
    return [STEMMER.stemWord(w) for w in words if len(w) > 2 and w not in STOPWORDS]


def term_id(term):
    """Номер слова в sparse-векторе (хэш, чтобы не хранить словарь)."""
    return zlib.crc32(term.encode("utf-8"))


def doc_vector(text, avg_len):
    """Sparse-вектор чанка: вес слова по формуле BM25 (без IDF)."""
    toks = tokens(text)
    length = len(toks) or 1
    indices, values = [], []
    for term, tf in Counter(toks).items():
        indices.append(term_id(term))
        values.append(tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / avg_len)))
    return indices, values


def query_vector(text):
    """Sparse-вектор вопроса: каждое слово с весом 1, остальное сделает IDF в Qdrant."""
    terms = sorted(set(tokens(text)))
    return [term_id(t) for t in terms], [1.0] * len(terms)
