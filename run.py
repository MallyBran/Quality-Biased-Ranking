import pandas as pd
import ir_datasets_owi
import ir_datasets
import pyterrier as pt
import os


# Switch between validation and test splits by commenting/uncommenting the appropriate block below

SPLIT   = "radboud-val"
OUTPUT  = "out"
DATA_DIR = "./data/val"
PARQUET  = "subsample_for_topics.parquet"
QRELS    = "qrels.txt"

#=======================================================================================================
#uncomment for test run and comment above

# SPLIT    = "radboud"
# OUTPUT   = "out_test"
# DATA_DIR = "./data/test"
# PARQUET  = "subsample_for_topics.parquet"
# QRELS    = "qrels.txt"


if __name__ == "__main__":
 
    pt.init()

    os.makedirs(OUTPUT, exist_ok=True)

    topics_link = os.path.expanduser("~/.ir_datasets/ows-curlie-2025/topics.tsv")
    topics_src  = os.path.abspath(f"{DATA_DIR}/topics.tsv")

    if os.path.islink(topics_link):
        os.remove(topics_link)

    os.symlink(topics_src, topics_link)

    ir_datasets_owi.register()
    dataset = ir_datasets.load(f"ows-curlie-2025/{SPLIT}")

    topics = pd.DataFrame([
        {"qid": str(q.query_id), "query": q.text}
        for q in dataset.queries_iter()
    ])

    # check to know before reranking if the correct queries are being used
    print(f"Loaded {len(topics)} topics")

    index_dir = os.path.abspath(os.path.join(OUTPUT, "index"))
    os.makedirs(index_dir, exist_ok=True)

    indexer = pt.IterDictIndexer(
        index_dir,
        overwrite=True,
        meta={"docno": 128},
        meta_reverse=["docno"],
        properties={
            "indexer.meta.forward.keylens": "128",
            "max.term.length": "128",
        }

    )

    records = [{"docno": str(doc.doc_id), "text": doc.default_text()} for doc in dataset.docs_iter()]
    index_ref = indexer.index(iter(records))

    print("Indexing done")


    # bm25 retrieval
    bm25 = pt.terrier.Retriever(index_ref, wmodel="BM25", num_results=1000) #here we use default k1 and b values, 1000 results per query as discussed
    results = bm25.transform(topics)

    run_path = os.path.join(OUTPUT, "run.txt")
    with open(run_path, "w") as f:
        for _, row in results.iterrows():
            f.write(f"{row['qid']} Q0 {row['docno']} {int(row['rank'])} {row['score']:.6f} pyterrier-bm25\n")