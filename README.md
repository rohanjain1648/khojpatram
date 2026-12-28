# KhojPatram

**Read with Patram 1.5, retrieve the page, look at it again, then cite it or say "Not found".**

BharatGen Patram Innovision Hackathon, Track 2 (Read, then retrieve).

[Video](https://youtu.be/wlag39ehw8g) · [Demo](https://rohanjain1648.github.io/khojpatram/) · [Write-up](https://rohanjain1648.github.io/khojpatram/writeup.pdf)

Reports hide their answers in tables, charts and scanned pages. KhojPatram lets you ask one question, in English or Hindi, across several PDFs. It returns a short answer with the document and page, or says "Not found".

## Results so far

This is search only, with the text stored in the PDF as the reader (our baseline). Each cell is how many of the 38 questions with a known page had that page in the top 3.

| Search | English questions | Hindi questions |
|---|---|---|
| Keyword (BM25) | 25 | 5 |
| Meaning (multilingual-e5-small) | 24 | 23 |
| Both combined | 26 | 18 |

- **Finding:** for Hindi questions over English documents, adding keyword search to meaning search made results worse (23 down to 18). In English the three setups are too close to call on 38 questions.
- **Not finished:** the Patram 1.5 model server failed while starting on our cloud GPU, so Patram has not been scored and we claim no Patram results.
- An AI assistant wrote the Hindi questions, and no native speaker has checked them.

## How it works

1. **Read.** Patram 1.5 looks at each page image once and writes Markdown.
2. **Chunk.** Tables stay whole and repeat their header row. Every chunk keeps its heading and page number.
3. **Find.** BM25 and a small multilingual embedding model (multilingual-e5-small) each rank the pages, and the two rankings are fused. Hindi questions can reach English pages through the embeddings.
4. **Look again.** Patram gets the *images* of the top 3 pages, not just the text it wrote earlier, and answers with a page number.
5. **Check.** Patram is asked whether every name, year and place in the question matches the page. If not, the answer becomes "Not found".

## Run the evaluation

```bash
pip install -r requirements.txt
python eval/run_eval.py                 # builds the PDF-text baseline and scores it, plus any Patram outputs in results/. No GPU needed
```

To regenerate every Patram output, use a 24 GB+ GPU. The easiest way is the [Colab notebook](https://colab.research.google.com/github/rohanjain1648/khojpatram/blob/main/notebook/khojpatram_colab.ipynb). On your own machine, accept the terms at [bharatgenai/Patram1.5-7B](https://huggingface.co/bharatgenai/Patram1.5-7B), start its vLLM server, then:

```bash
PATRAM_URL=http://localhost:8000/v1 python eval/gpu_run.py
```

## Use your own documents

```bash
export PATRAM_URL=http://localhost:8000/v1
python -m khoj ingest report.pdf circular.pdf scan.png
python -m khoj ask "How much was the proposed dividend in 2002?"
```

Without `PATRAM_URL`, the weights load in-process with Transformers (20 GB+ GPU; `pip install torch==2.10.0 torchvision transformers==4.57.6 accelerate einops`).

## What we test on

- **Benchmark:** 4 documents, 72 pages and all 59 of their questions from [MMLongBench-Doc](https://github.com/mayubo2333/MMLongBench-Doc) (Apache-2.0). One is an Indian annual report. 21 of the 59 questions cannot be answered from the documents.
- **Harder than the original task:** the benchmark names the document for each question. We search all 72 pages together.
- **Hindi set:** the same 59 questions translated into Hindi by an AI model (Claude). No native speaker has checked them yet.
- **Other readers compared:** the PDF's own text layer (PyMuPDF) and Tesseract OCR, with the same chunking, search and answering model.
- **Scoring:** the benchmark's official answer rules, with no LLM judge. Unlike the official pipeline, we ask Patram for a short answer directly instead of extracting it with GPT-4o, so scores are not comparable with the public leaderboard.

The PDFs are downloaded from the benchmark when needed and are not stored here.

## Licence

Code: Apache-2.0. Patram 1.5 weights: Apache-2.0 (BharatGen). Benchmark questions: MMLongBench-Doc, Apache-2.0. Documents belong to their publishers.
