import os
import numpy as np
import pandas as pd
import pytrec_eval
import json

from feature_extractor import extract_features, load_stopwords

def load_qrels(qrels_path):
    qrels = {}

    with open(qrels_path) as f:
        for line in f:
            qid, _, docno, rel = line.strip().split()
            qrels.setdefault(qid, {})[docno] = int(rel)
    return qrels

def load_run(run_path):
    rows = []
    with open(run_path) as f:
        for line in f:
            qid, _, docno, rank, score, run_id = line.strip().split()
            rows.append({
                "qid": qid,
                "docno": docno,
                "bm25_score": float(score)
            })
    return pd.DataFrame(rows)

def compute_final_scores(run_df, features_df, lambdas, feature_cols):
    merged = run_df.merge(features_df, on="docno", how="left")

    for col in feature_cols:
        merged[col] = merged[col].fillna(0)


    merged["final_score"] = merged["bm25_score"] + sum(
        lambdas[feat] * merged[feat] for feat in feature_cols
    )
    return merged

def evaluate(run_dict, qrels, metrics=("ndcg_cut_10", "map", "recip_rank")):
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, set(metrics))
    results = evaluator.evaluate(run_dict)

    return {
        m: sum(r[m] for r in results.values()) / len(results)
        for m in metrics
    }

def df_to_run_dict(df, score_col="final_score"):
    run = {}
    for _, row in df.iterrows():
        run.setdefault(row["qid"], {})[row["docno"]] = float(row[score_col])
    return run

def write_run(df, output_path, score_col="final_score", run_id="qb_rank-bm25"):

    with open(output_path, "w") as f:
        for qid, group in df.groupby("qid"):
            ranked = group.sort_values(score_col, ascending=False).reset_index(drop=True)

            for rank, row in ranked.iterrows():
                f.write(f"{qid} Q0 {row['docno']} {rank+1} {row[score_col]:.6f} {run_id}\n")

    print(f"wrote: {output_path}")

def coordinate_ascent(run_df, features_df, qrels, feature_cols, n_iterations=30, step=0.05):
    lambdas = {f: 0.0 for f in feature_cols}

    def score(lam):
        scored = compute_final_scores(run_df, features_df, lam, feature_cols)
        return evaluate(df_to_run_dict(scored), qrels)["ndcg_cut_10"]

    best = score(lambdas)

    print(f"starting NDCG@10: {best:.4f}")

    for iteration in range(n_iterations):
        improved = False
        for feat in feature_cols:
            original = lambdas[feat]
            best_val = original
            best_s   = best

            for delta in [step, -step, step*2, -step*2, step*3, -step*3]:
                lambdas[feat] = original + delta
                s = score(lambdas)
                if s > best_s:
                    best_s   = s
                    best_val = lambdas[feat]

            lambdas[feat] = best_val
            if best_val != original:
                best = best_s
                improved = True

        print(f"iteration {iteration+1:2d}: NDCG@10 = {best:.4f}")
        if not improved:
            print("converged")
            break

    return lambdas, best

if __name__ == "__main__":
    # set these to match the radboud-val split paths from run.py

    parquet_path   = "./data/val/subsample.parquet"
    qrels_path     = "./data/val/qrels.txt"
    stopwords_path = "stopword-list.txt"
    input_run      = "out/run.txt"

    docs_df   = pd.read_parquet(parquet_path)
    run_df    = load_run(input_run)
    qrels     = load_qrels(qrels_path)
    stopwords = load_stopwords(stopwords_path)

    print("extracting features")
    features_df  = extract_features(docs_df, stopwords)
    feature_cols = ["numTitleTerms", "stopCover", "urlDepth", "entropy", "hasKeywords", "fracStops", "numVisTerms", "avgTermLen", "fracAnchorText", "fracVisText", "numOutLinks", "hasDescription", "hasAuthor", "numImageLinks", "descriptionLen", "hasSchemaMetadata", "hasOpenGraph", "hasCurlieLabel", "isGenAI", "isValid"]
    #note for clarification: isGenAI is a feature that indicates wheter a page can be processed by AI models

    bm25_run_dict = {}

    with open(input_run) as f:
        for line in f:
            qid, _, docno, _, score, _ = line.strip().split()
            bm25_run_dict.setdefault(qid, {})[docno] = float(score)

    bm25_scores = evaluate(bm25_run_dict, qrels)
    print(f"\nBM25 baseline: NDCG@10={bm25_scores['ndcg_cut_10']:.4f}")

    best_lambdas, best_ndcg = coordinate_ascent(run_df, features_df, qrels, feature_cols, step=0.05)

    print(f"\nlambda for each feature: ")
    for feat, lam in sorted(best_lambdas.items(), key=lambda x: abs(x[1]), reverse=True):
        print(f"  {feat:<25}: {lam:+.3f}")

    final_df  = compute_final_scores(run_df, features_df, best_lambdas, feature_cols)
    qb_scores = evaluate(df_to_run_dict(final_df), qrels)

    #model used for re-ranking
    model = {
        "lambdas":      {k: float(v) for k, v in best_lambdas.items()},
        "feature_cols": feature_cols,
    }


    os.makedirs("out", exist_ok=True)
    with open("out/model.json", "w") as f:
        json.dump(model, f, indent=2)
    

    write_run(final_df, "out/run_qb.txt", run_id="qb_rank-bm25")