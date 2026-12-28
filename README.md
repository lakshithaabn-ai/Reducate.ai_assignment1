# Offline Curriculum Assistant

Question answering over one PDF, fully on a laptop (8 GB RAM). Internet is needed only for setup.

## Setup
1. Install Python 3.10+ and Ollama (https://ollama.com/download).
2. Download the models:

       ollama pull qwen3.5:2b
       ollama pull nomic-embed-text

3. Install packages: `pip install -r requirements.txt`
4. Put your PDF (40+ pages) in this folder as `document.pdf`.
5. Run: `python -m streamlit run app.py`

## Evaluate
    python evaluate.py vector      # before
    python evaluate.py hybrid      # after
Open each results CSV, put 1 or 0 in `correct` and `made_up`, then:

    python evaluate.py report results_vector.csv
    python evaluate.py report results_hybrid.csv

For an absent question, "Not found in the document." is correct.

## How it works
PDF text, page-wise chunks, embeddings (plus BM25 keywords in hybrid mode), top 4 passages, small model.

## Limits
Scanned pages and complex tables may be read badly. Small models can still make mistakes, so check the cited passage.
