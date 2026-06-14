import os
import json
import numpy as np
import pandas as pd
import pytrec_eval
from scipy import stats
from feature_extractor import extract_features, load_stopwords

def load_run(run_path):
    rows = []

    with open(run_path) as f:
        for line in f:
            qid, _, docno, rank, score, run_id = line.strip().split()
            rows.append({"qid": qid, "docno": docno, "bm25_score": float(score)})
    return pd.DataFrame(rows)

def load_qrels(path):

    qrels = {}
    with open(path) as f:
        for line in f:
            qid, _, docno, rel = line.strip().split()
            qrels.setdefault(qid, {})[docno] = int(rel)

    return qrels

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
    if not results:
        run_qids  = set(run_dict.keys())
        qrel_qids = set(qrels.keys())
        common    = run_qids & qrel_qids
        print(f"  WARNING: no common queries between run ({len(run_qids)} qids) "
              f"and qrels ({len(qrel_qids)} qids), overlap={len(common)}")
        print(f"  run sample:  {sorted(run_qids)[:5]}")
        print(f"  qrel sample: {sorted(qrel_qids)[:5]}")
        return {m: 0.0 for m in metrics}
    return {
        m: sum(r[m] for r in results.values()) / len(results)
        for m in metrics
    }

def evaluate_per_query(run_dict, qrels):
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"})
    results = evaluator.evaluate(run_dict)
    return {qid: results[qid]["ndcg_cut_10"] for qid in results}

def df_to_run_dict(df, score_col="final_score"):
    run = {}
    for _, row in df.iterrows():
        run.setdefault(row["qid"], {})[row["docno"]] = float(row[score_col])
    return run

def write_run(df, output_path, score_col="final_score", run_id="qb_rank-bm25"):
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        for qid, group in df.groupby("qid"):
            ranked = group.sort_values(score_col, ascending=False).reset_index(drop=True)
            for rank, row in ranked.iterrows():
                f.write(
                    f"{qid} Q0 {row['docno']} {rank+1} {row[score_col]:.6f} {run_id}\n"
                )
    print(f"wrote: {output_path} ({len(df)} lines)")


if __name__ == "__main__":
    #update paths to match previously ran files
    run_path      = "out_test/run.txt"
    parquet_path  = "./data/test/subsample.parquet"
    model_path    = "out/model.json"
    stopwords_path = "stopword-list.txt"
    output_path   = "out_test/run_qb.txt"
    qrels_path    = "./data/test/qrels.txt"
    run_id        = "qb_rank-bm25"

    with open(model_path) as f:
        model = json.load(f)
        
    lambdas      = model["lambdas"]
    feature_cols = model["feature_cols"]


    stopwords = load_stopwords(stopwords_path)

    print("\n loading run")
    run_df = load_run(run_path)
    print(f"  {len(run_df)} lines, {run_df['qid'].nunique()} queries")


    docs_df     = pd.read_parquet(parquet_path)
    features_df = extract_features(docs_df, stopwords)


    #scoring
    final_df = compute_final_scores(run_df, features_df, lambdas, feature_cols)

    write_run(final_df, output_path, run_id=run_id)

    
  
    qrels = load_qrels(qrels_path)

    bm25_dict = {}
    with open(run_path) as f:
        for line in f:
            qid, _, docno, _, score, _ = line.strip().split()
            bm25_dict.setdefault(qid, {})[docno] = float(score)

    bm25_scores = evaluate(bm25_dict, qrels)
    qb_scores   = evaluate(df_to_run_dict(final_df), qrels)

    print(f"\n{'Metric':<20} {'BM25':>10} {'qb_rank':>10} {'Delta':>10}")
    for m in ("ndcg_cut_10", "map", "recip_rank"):
        b = bm25_scores[m]
        q = qb_scores[m]
        print(f"{m:<20} {b:>10.4f} {q:>10.4f} {q-b:>+10.4f}")

    bm25_per_q = evaluate_per_query(bm25_dict, qrels)
    qb_per_q   = evaluate_per_query(df_to_run_dict(final_df), qrels)

    qids      = sorted(qrels.keys())
    bm25_list = [bm25_per_q.get(q, 0) for q in qids]
    qb_list   = [qb_per_q.get(q, 0) for q in qids]

    stat, p_value = stats.wilcoxon(bm25_list, qb_list)
    print(f"\n p-value: {p_value:.4f}")

    print(f"\n{'qid':<6} {'BM25':>8} {'QB_rank':>8} {'diff':>8}")
    for qid in qids:
        b = bm25_per_q.get(qid, 0)
        q = qb_per_q.get(qid, 0)
        print(f"{qid:<6} {b:>8.4f} {q:>8.4f} {q-b:>+8.4f}")