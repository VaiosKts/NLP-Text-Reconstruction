# NLP Text Reconstruction

## Overview

This project includes:

- Three text reconstruction pipelines: custom rules (spaCy), LanguageTool (grammar correction), and T5 paraphrasing.
- Text analysis using embeddings and cosine similarity with **GloVe**, **FastText**, (optionally) **Word2Vec**, and **BERT/Sentence-Transformers**.
- 2D dimensionality reduction and visualization using **PCA** and **t-SNE**.
- Reproducible experiments and results using **Conda** and **Poetry**.

## 0) Prerequisites

- Python **3.10–3.12**
- [Conda](https://docs.conda.io/en/latest/miniconda.html)
- [Poetry](https://python-poetry.org/docs/#installation)
- (Optional) **Java 11+** if you want to run LanguageTool locally.

## 1) Environment Setup

```bash
conda create -n nlp-recon python=3.11 -y
conda activate nlp-recon

# If Poetry is not already installed:
# pipx install poetry   # or: pip install --user poetry
poetry install
```

> If `torch` fails to install on your system, install a compatible version first and then run `poetry install` again.

## 2) (Optional) LanguageTool Setup

LanguageTool is used for grammar checking and correction. It requires Java.

If Java is not installed, the code will automatically **skip** this pipeline.

```bash
java -version  # should display something like 'openjdk version "17..."'
```

## 3) Download the Small English spaCy Model

```bash
python -m spacy download en_core_web_sm
```

## 4) Run Deliverable 1 (Text Reconstruction)

```bash
poetry run python scripts/run_pipelines.py
```

The results are saved to:

- `outputs/reconstructions.json`
- `outputs/reconstructed_texts.txt`

## 5) Run Deliverable 2 (Embeddings, Similarity, and Visualizations)

```bash
poetry run python scripts/run_embeddings.py
```

The following files will be generated:

- `outputs/similarity_scores.csv`
- `outputs/embeddings_2d_pca.png`
- `outputs/embeddings_2d_tsne.png`

## 6) (Optional) Running Without Large Models

The `run_embeddings.py` script uses **GloVe** and **FastText** through `gensim.downloader`.

If downloading the models is not possible (e.g., due to network restrictions), you can download the models manually or modify the code to use local model paths.
