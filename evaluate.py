import gzip
import numpy as np
import pytrec_eval
from scipy import stats

def load_qrels(path):
    qrels = {}
    f = gzip.open(path, "rt") 

    for line in f:
        parts = line.strip().split()
        if len(parts) < 4:
            continue
        qid, _, docno, rel = parts
        qrels.setdefault(qid, {})[docno] = int(rel)
    f.close()
    return qrels

def load_run(path):
    run = {}
    f = open(path)
    for line in f:
        parts = line.strip().split()
        if len(parts) < 6:
            continue
        qid, _, docno, _, score, _ = parts
        run.setdefault(qid, {})[docno] = float(score)
    f.close()
    
    return run


qrels      = load_qrels("qrels.trec10.main_web.gz")
bm25_run   = load_run("out_wt10g/run_bm25.txt")
qb_run     = load_run("out_wt10g/quality_biased_run.txt")

METRICS  = ("ndcg_cut_10", "map", "recip_rank")
evaluator    = pytrec_eval.RelevanceEvaluator(qrels, set(METRICS))
bm25_results = evaluator.evaluate(bm25_run)
qb_results   = evaluator.evaluate(qb_run)

all_queries = sorted(set(bm25_results) & set(qb_results))


print(f"{'Metric':<20} {'BM25':>10} {'QB':>10} {'Diff':>8} {'p-val':>10}")  #for readability the output is spaced


for metric in METRICS:
    bm25_scores = [bm25_results[q][metric] for q in all_queries]
    qb_scores   = [qb_results[q][metric] for q in all_queries]
    bm25_avg    = np.mean(bm25_scores)
    qb_avg      = np.mean(qb_scores)
    delta       = qb_avg - bm25_avg
    _, p        = stats.wilcoxon(bm25_scores, qb_scores, zero_method="wilcox")
    print(f"{metric:<20} {bm25_avg:>10.4f} {qb_avg:>10.4f} {delta:>+8.4f} {p:>10.4f}")

print(f"Evaluated on {len(all_queries)} queries\n")