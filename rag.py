"""Offline question answering over one PDF: retrieve passages, then ask a small local model."""
import re
import pymupdf
import numpy as np
import torch  # pyright: ignore[reportMissingImports]
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer  # pyright: ignore[reportMissingImports]
from transformers import AutoModelForCausalLM, AutoTokenizer  # pyright: ignore[reportMissingImports]

LLM = "Qwen/Qwen2.5-0.5B-Instruct"  # about 0.5 billion parameters, Apache 2.0
EMBED = "BAAI/bge-small-en-v1.5"
PDF = "document.pdf"
NOT_FOUND = "Not found in the document."


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunks(path, size=180, overlap=40):
    """Split each page into overlapping word chunks, so every chunk has one exact page number."""
    chunks = []
    for page_no, page in enumerate(pymupdf.open(path), start=1):
        tokens = page.get_text().split()
        for start in range(0, len(tokens), size - overlap):
            chunks.append({"page": page_no, "text": " ".join(tokens[start:start + size])})
            if start + size >= len(tokens):
                break
    return chunks


def load(loader, name, **options):
    """Use the saved copy if there is one (works offline); download only the first time."""
    try:
        return loader(name, local_files_only=True, **options)
    except OSError:
        return loader(name, local_files_only=False, **options)


class Assistant:
    def __init__(self, path=PDF):
        self.chunks = load_chunks(path)
        if not self.chunks:
            raise ValueError("No text found. Is this a scanned PDF?")
        texts = [c["text"] for c in self.chunks]
        self.embedder = load(SentenceTransformer, EMBED, device="cpu")
        self.vectors = self.embedder.encode(texts, batch_size=16, normalize_embeddings=True)
        self.tokenizer = load(AutoTokenizer.from_pretrained, LLM)
        self.model = load(AutoModelForCausalLM.from_pretrained, LLM, dtype=torch.float32)
        self.bm25 = BM25Okapi([words(t) for t in texts])

    def retrieve(self, question, mode="vector", k=4):
        query = "Represent this sentence for searching relevant passages: " + question
        sims = self.vectors @ self.embedder.encode(query, normalize_embeddings=True)
        order = np.argsort(-sims)
        if mode == "hybrid":
            # Reciprocal rank fusion: a chunk ranked high by either method scores high.
            keyword_order = np.argsort(-self.bm25.get_scores(words(question)))
            score = np.zeros(len(self.chunks))
            for ranking in (order, keyword_order):
                for rank, i in enumerate(ranking):
                    score[i] += 1 / (60 + rank)
            order = np.argsort(-score)
        return [self.chunks[i] for i in order[:k]]

    def ask(self, question, mode="vector"):
        passages = self.retrieve(question, mode)
        context = "\n\n".join(f"[Page {p['page']}] {p['text']}" for p in passages)
        system = (
            "Answer ONLY from the passages. Be brief and cite pages like (Page 3). "
            f"If the passages do not contain the answer, reply exactly: {NOT_FOUND}"
        )
        inputs = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"},
            ],
            add_generation_prompt=True, return_tensors="pt", return_dict=True,
        )
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=80, do_sample=False)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), passages