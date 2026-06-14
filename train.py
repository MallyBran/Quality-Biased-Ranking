import gzip
import json
import os
import numpy as np
import pandas as pd
import duckdb
import pytrec_eval

from feature_extractor_wt10g import extract_features, load_stopwords, wt10g_to_df

#set these according to experimental setup
DB_PATH  = "wt10g.db"
QRELS    = "qrels.trec10.main_web.gz"
BM25_RUN = "out_wt10g/run_bm25.txt"
OUTPUT   = "out_wt10g"

FEATURE_COLS = [
    "numTitleTerms",
    "urlDepth",
    "entropy",
    "hasKeywords",
    "fracStops",
    "stopCover",
    "numVisTerms",
    "avgTermLen",
    "fracAnchorText",
    "fracVisText",
    "numOutLinks",
    "hasDescription",
    "hasAuthor",
    "numImageLinks",
    "descriptionLen",
    "hasSchemaMetadata",
    "hasOpenGraph",
    "hasCurlieLabel",
    "isGenAI",
    "isValid",
]

def load_qrels(path):
    qrels = {}
    f = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
    for line in f:
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        qid, _, docno, rel = parts
        qrels.setdefault(qid, {})[docno] = int(rel)
    f.close()
    return qrels


def load_run(path):
    rows = []
    f = open(path)
    for line in f:
        qid, _, docno, _, score, _ = line.strip().split()
        rows.append({"qid": qid, "docno": docno, "bm25_score": float(score)})
    f.close()
    df = pd.DataFrame(rows)
    print(f"Loaded run: {len(df)} rows, {df['qid'].nunique()} queries")
    return df


def fetch_html(db_path, docnos):
    con = duckdb.connect(db_path, read_only=True)
    placeholders = []
    for d in docnos:
        placeholders.append(f"'{d}'")
    rows = con.execute(
        f"SELECT did, html, url FROM documents WHERE did IN ({','.join(placeholders)})"
    ).fetchall()
    con.close()
    lookup = {}
    for did, html, url in rows:
        lookup[did] = {"html": html or "", "url": url or ""}
    print(f"fetched {len(lookup):,} docs")
    return lookup


def get_features(run_df, db_path):
    retrieved_docnos = list(run_df["docno"].unique())
    lookup = fetch_html(db_path, retrieved_docnos)

    docs = []
    for d in retrieved_docnos:
        if d in lookup:
            entry = {"docno": d}
            entry.update(lookup[d])
            docs.append(entry)

    print(f"Extracting features for {len(docs):,} docs...")
    df_docs = wt10g_to_df(docs)
    stopwords = load_stopwords()
    return extract_features(df_docs, stopwords)


#scoring + evaluation

def compute_final_scores(run_df, features_df, lambdas):
    merged = run_df.merge(features_df, on="docno", how="left")
    for col in FEATURE_COLS:
        merged[col] = merged[col].fillna(0)

    quality_score = sum(lambdas[feat] * merged[feat] for feat in FEATURE_COLS)
    merged["final_score"] = merged["bm25_score"] + quality_score
    return merged


def df_to_run_dict(df, score_col="final_score"):
    run = {}
    for _, row in df.iterrows():
        run.setdefault(row["qid"], {})[row["docno"]] = float(row[score_col])
    return run


def evaluate(run_dict, qrels, metrics=("ndcg_cut_10", "map", "recip_rank")):
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, set(metrics))
    results = evaluator.evaluate(run_dict)
    averaged = {}
    for m in metrics:
        total = 0
        for r in results.values():
            total += r[m]
        averaged[m] = total / len(results)
    return averaged

# coordinate ascent

def coordinate_ascent(run_df, features_df, qrels, n_iterations=30, step=0.05):
    lambdas = {f: 0.0 for f in FEATURE_COLS}

    def score(lam):
        scored = compute_final_scores(run_df, features_df, lam)
        return evaluate(df_to_run_dict(scored), qrels)["ndcg_cut_10"]

    best = score(lambdas)
    print(f"starting NDCG@10: {best:.4f}")

    for iteration in range(n_iterations):
        improved = False
        for feat in FEATURE_COLS:
            original = lambdas[feat]
            best_val, best_s = original, best
            for delta in [step, -step, step*2, -step*2, step*3, -step*3]:
                lambdas[feat] = original + delta
                s = score(lambdas)
                if s > best_s:
                    best_s, best_val = s, lambdas[feat]
            lambdas[feat] = best_val
            if best_val != original:
                best, improved = best_s, True

        print(f"  Iteration {iteration+1:2d}: NDCG@10 = {best:.4f}")
        if not improved:
            print("  Converged.")
            break

    return lambdas, best

# cross validation

def cross_validate(run_df, features_df, qrels, n_folds=5):
    all_qids = sorted(qrels.keys())
    np.random.seed(67)
    np.random.shuffle(all_qids)
    folds = np.array_split(all_qids, n_folds)

    cv_scores = []

    for fold_idx, test_qids in enumerate(folds):
        test_qids  = list(test_qids)
        train_qids = [q for q in all_qids if q not in test_qids]
        print(f"\nFold {fold_idx+1}/{n_folds}, train: {len(train_qids)} queries, test: {len(test_qids)} queries")

        train_qrels = {q: qrels[q] for q in train_qids}

        learned_lambdas, _ = coordinate_ascent(
            run_df[run_df["qid"].isin(train_qids)],
            features_df,
            train_qrels,
        )

        test_qrels = {q: qrels[q] for q in test_qids}

        scored     = compute_final_scores(run_df[run_df["qid"].isin(test_qids)], features_df, learned_lambdas)
        fold_score = evaluate(df_to_run_dict(scored), test_qrels)["ndcg_cut_10"]
        cv_scores.append(fold_score)
        print(f"  Fold {fold_idx+1} test NDCG@10: {fold_score:.4f}")

    print(f"\n{n_folds} fold CV avg NDCG@10: {np.mean(cv_scores):.4f} diff: {np.std(cv_scores):.4f}")
    return cv_scores

# save model and run

def save_model(lambdas, cv_scores, output):
    model = {
        "lambdas":      {k: float(v) for k, v in lambdas.items()},
        "feature_cols": FEATURE_COLS,
        "cv_ndcg":      float(np.mean(cv_scores)),
    }
    path = os.path.join(output, "model_wt10g.json")
    f = open(path, "w")
    json.dump(model, f, indent=2)
    f.close()

def write_run(final_df, output):
    path = os.path.join(output, "quality_biased_run.txt")
    f = open(path, "w")
    for qid, group in final_df.groupby("qid"):
        ranked = group.sort_values("final_score", ascending=False).reset_index(drop=True)
        for rank, row in ranked.iterrows():
            f.write(f"{qid} Q0 {row['docno']} {rank+1} {row['final_score']:.6f} wt10g-quality-biased\n")
    f.close()

qrels       = load_qrels(QRELS)
run_df      = load_run(BM25_RUN)
features_df = get_features(run_df, DB_PATH)

cv_scores = cross_validate(run_df, features_df, qrels)

best_lambdas, best_ndcg = coordinate_ascent(run_df, features_df, qrels)

print(f"\nFinal lambdas:")
for feat, lam in sorted(best_lambdas.items(), key=lambda x: abs(x[1]), reverse=True):
    print(f"  {feat:<25}: {lam:+.3f}")

bm25_scores = evaluate(df_to_run_dict(run_df, score_col="bm25_score"), qrels)
final_df    = compute_final_scores(run_df, features_df, best_lambdas)

print(f"\n5-fold CV estimate: {np.mean(cv_scores):.4f}")
print(f"Difference between train and cross-validation:   {best_ndcg - np.mean(cv_scores):+.4f}")

save_model(best_lambdas, cv_scores, OUTPUT)
write_run(final_df, OUTPUT)