import os
import wget

def download_data(filename, url):
    if not os.path.exists(filename):
        wget.download(url, out=filename)

def read_and_split_text(filename, max_words=120, overlap=30):
    with open(filename, "r", encoding="utf-8") as f:
        words = f.read().split()

    chunks = []
    start = 0
    while start < len(words):
        end = start + max_words
        chunks.append(" ".join(words[start:end]))
        start = end - overlap

    return chunks
