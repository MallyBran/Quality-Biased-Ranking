import os
import re
import duckdb
import pandas as pd
import pyterrier as pt

if not pt.java.started():
    pt.java.init()

DB_PATH    = "wt10g.db" 
OUTPUT     = "out_wt10g"
SKIP_INDEX = True  # set to True after building index to reuse it

def load_topics(path):
    with open(path) as f:
        raw = f.read()
    rows = []
    for block in re.split(r"</top>", raw):
        num_m   = re.search(r"<num>\s*Number:\s*(\d+)", block)
        title_m = re.search(r"<title>\s*(.+?)(?=\n<|\Z)", block, re.S)
        if not num_m or not title_m:
            continue
        rows.append({"qid": num_m.group(1).strip(), "query": title_m.group(1).strip()})
    df = pd.DataFrame(rows)
    return df
    

def docs_iter(db_path):
    con = duckdb.connect(db_path, read_only=True)
    result = con.execute("SELECT did, content FROM documents")
    while True:
        batch = result.fetchmany(10000)
        if not batch:
            break
        for did, content in batch:
            yield {"docno": str(did), "text": content or ""}
    con.close()

index_dir     = os.path.abspath(os.path.join(OUTPUT, "index"))
bm25_run_path = os.path.join(OUTPUT, "run_bm25.txt")
os.makedirs(index_dir, exist_ok=True)

topics = load_topics("topics.501-550.txt")

if not SKIP_INDEX:
    
    indexer = pt.IterDictIndexer(
        index_dir, overwrite=True,
        meta={"docno": 128}, meta_reverse=["docno"],
        properties={"indexer.meta.forward.keylens": "128", "max.term.length": "128"},
    )

    indexer.index(docs_iter(DB_PATH))
    print("indexing complete")
else:
    print(f"using existing index at {index_dir}")

bm25 = pt.terrier.Retriever(pt.IndexFactory.of(index_dir), wmodel="BM25", num_results=1000)

results = bm25.transform(topics)
print(f"retrieved {len(results)} rows")

f = open(bm25_run_path, "w")
for _, row in results.iterrows():
    f.write(f"{row['qid']} Q0 {row['docno']} {int(row['rank'])} {row['score']:.6f} wt10g-bm25\n")
f.close()

print(f"location of bm25 run: {bm25_run_path}")