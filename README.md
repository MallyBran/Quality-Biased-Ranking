# Quality-biased re-ranking experiments

This repository stores code for thesis of B. Mallý.

Thesis title:

**Quality-Biased Re-Ranking of Web Doc-
uments on the Open Web Search 2025
Collection**

There Two experiments: Curlie (OWS-Curlie-2025 test collection) and WT10g with TREC 2001 query set.
Both use the same approach: BM25 retrieval + coordinate ascent on quality features.
In order to switch between the two experiments, see branches. For further details and results achieved please see the Thesis.


## Curlie

### Files

| File | Use |
|---|---|
| `run.py` | Index OWS-Curlie docs + BM25 retrieval |
| `feature_extractor.py` | Extract 20 quality features from parquet |
| `quality_reranker.py` | Coordinate ascent on val split |
| `apply_reranker.py` | Apply saved model to test split |
| `evaluate.py` | Compare BM25 vs QB |
| `stopword-list.txt` | Stopwords list |


Curlie 2025 test collection splits used during our experiment:

| Split | Use |
|---|---|
| `radboud-val` | training |
| `radboud` | test with evaluation |

### Pipeline

```bash
# Step 1 — index + BM25 retrieval
# Edit the split block at the top of run.py to select radboud-val or radboud by commentig out the other and then:
python run.py

# Step 2 — train model on val split, no selection here, only specify paths:
python quality_reranker.py

# Step 3 — apply model to test split
python apply_reranker.py

# Step 4 — evaluate the performance
python evaluate.py
```

##  WT10g

Download queries and qrels from:
**https://trec.nist.gov/data/t10.web.html**

### Files

| File | Use |
|---|---|
| `index_wt10g.py` | Parse raw WT10g files |
| `retrieve.py` | PyTerrier BM25 retrieval |
| `feature_extractor_wt10g.py` | Extract quality features from DuckDB HTML |
| `train.py` | Coordinate ascent and 5-fold CV |
| `evaluate.py` | Compare BM25 vs QB |
| `stopword-list.txt` | Stopwords list|

### Pipeline

```bash
# Step 1 — build DuckDB from raw WT10g files
python index_wt10g.py /path/to/wt10g

# Step 2 — BM25 retrieval
python retrieve.py

# Step 3 — train model (coordinate ascent and 5-fold CV)
python train.py

# Step 4 — evaluate
python evaluate.py
```
