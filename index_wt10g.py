import duckdb
import gzip
import os
import pathlib
import re
import sys

'''
This code is based on the code provided by Djoerd Hiemstra, and I would like to thank him here for that.
The code was modified to store the HTML content and URL in the duckdb database, 
extract some of the quality features which will be used for training the quality-biased model
'''

def extract_url(dochdr: str):
    first = dochdr.strip().split()[0]
    return first if first.startswith("http") else ""


def analyze_docs(con, filepath: str):

    f = gzip.open(filepath, "r")
    content = f.read().decode("ascii", errors="ignore")
    f.close()
    
    content = content.replace("\0", " ")  # strip null bytes, had issues with some files
    content = re.sub(r"\n|\r", " ", content)
    sql_rows = []
    

    for page in re.split(r"</DOC>", content):
        m = re.search(r"<DOCNO>([^<]+)<", page)
        if not m:
            continue
        docno = m.group(1).strip()

        hdr_match = re.search(r"<DOCHDR>(.*?)</DOCHDR>", page, re.S)
        url = extract_url(hdr_match.group(1)) if hdr_match else ""

        html = page
        html = re.sub(r"<DOCNO>[^<]+</DOCNO>", " ", html)
        html = re.sub(r"<DOCOLDNO>[^<]+</DOCOLDNO>", " ", html)
        html = re.sub(r"<DOCHDR>.*?</DOCHDR>", " ", html, flags=re.S)
        html = re.sub(r"<DOC>", " ", html)
        html = html.strip()

        # plain text needed for BM25
        text = re.sub(r"<script[^>]*>.*?</script>", " ", html, flags=re.I | re.S)
        text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
        text = re.sub(r"<[^<]+>", " ", text)
        text = re.sub(r"[^a-zA-Z]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()

        text_safe  = text.replace("'", "''")
        html_safe  = html.replace("'", "''")
        url_safe   = url.replace("'", "''")
        docno_safe = docno.replace("'", "''") 

        sql_rows.append(f"('{docno_safe}', '{text_safe}', '{html_safe}', '{url_safe}')")
      
    if sql_rows:
        con.sql(
            "INSERT INTO documents(did, content, html, url) VALUES "
            + ",".join(sql_rows)
        )



base_dir = sys.argv[1] #read path to WT10g files
DBNAME   = "wt10g.db"

#safety check
if pathlib.Path(DBNAME).is_file():
    raise ValueError(f"{DBNAME} already exists.")

con = duckdb.connect(DBNAME)
con.sql(""" CREATE TABLE documents (did  TEXT, content TEXT, html TEXT, url TEXT)""") 

for dir in sorted(os.listdir(base_dir)):
    if dir.startswith('WT'):
        dir_path = os.path.join(base_dir, dir)
        
        if os.path.isdir(dir_path):
            print(dir)
            
            for file in sorted(os.listdir(dir_path)):
                print("  " + file)
                file_path = os.path.join(dir_path, file)
                analyze_docs(con, file_path) 

print("\n indexing to duckdbdone")
con.close()