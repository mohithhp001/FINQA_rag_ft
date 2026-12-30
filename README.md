# FINQA

Ask questions of HDFC Bank's FY2023-24 and FY2024-25 annual reports. Every answer is quoted from the report, with its source. When the reports don't hold the answer, FINQA says so.

```
$ finqa ask "What was the gross NPA ratio in FY2024-25?"
```

It runs offline with no GPU and no API key.

## Results

Measured on 24 questions with known figures and 5 that the reports cannot answer. A passage counts as correct only if it is from the right year and states the right figure.

| Search method | Correct passage first | Correct passage in top 5 | MRR |
|---|---|---|---|
| BM25 | 21% | 54% | 0.36 |
| BM25 + year filter | 29% | 79% | 0.47 |
| Hybrid | 29% | 92% | 0.52 |
| Dense + year filter | **58%** | 92% | **0.71** |
| Hybrid + year filter | 50% | **96%** | 0.68 |

- The quoted answer contained the right figure for **20 of 24** questions.
- All **5 of 5** unanswerable questions were declined.

The two fixes do different jobs. Adding dense search gets the right passage into the top five, from 54% to 92%. Reading the year in the question gets it to first place, from 29% to 50% on top of hybrid search. About a third of the ten-word phrases in the FY2024-25 report also appear in the FY2023-24 one, so without the year a third of keyword results come from the wrong report.

I used this question set while building the system, so expect lower scores on new questions. Reproduce the table with `finqa eval`.

## Install

```bash
pip install -e .
finqa ask "How much were total deposits in FY25?"
finqa eval
```

Optional extras:

```bash
pip install -e ".[app]" && streamlit run app.py     # web page
pip install -e ".[neural]"                          # neural embeddings and re-ranking
finqa --embedder sentence-transformers/all-MiniLM-L6-v2 --reranker cross-encoder/ms-marco-MiniLM-L-6-v2 eval
pip install -e ".[llm]" && finqa ask "..." --llm    # answers written by any OpenAI-compatible model
```

The table above uses the default offline setup, not the neural models.

## How it works

1. **Clean.** The PDF text turned the rupee sign into a letter, as in `H27,14,714.9`. That is repaired first.
2. **Search.** BM25 catches exact terms and a dense index (latent semantic analysis by default) catches related wording. Reciprocal rank fusion combines them.
3. **Filter by year.** "FY25", "FY2024-25" and "March 31, 2025" all mean the same report.
4. **Quote.** The answer must hold the right kind of figure, a percentage for a ratio or an amount for deposits, close to the words asked about.
5. **Check whose figure it is.** The reports also cover subsidiaries, whose ratios read exactly like the bank's. Passages about them are ranked down.

## Where it still fails

It misses net interest income in both years, where the figure sits in a chart whose text came out scrambled. It also misses the employee count, and one phrasing of total deposits.

This began as a group assignment at BITS Pilani and was rewritten in 2026. Report text belongs to HDFC Bank. This project is not affiliated with the bank and is not financial advice. Code is Apache 2.0 licensed.
