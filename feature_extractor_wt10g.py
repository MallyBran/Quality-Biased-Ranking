import os
import re
import math
import numpy as np
import pandas as pd
from collections import Counter
from urllib.parse import urlparse

stopwords = os.path.join(os.path.dirname(__file__), "stopword-list.txt")

def load_stopwords(path=None):
    path = path or stopwords
    with open(path) as f:
        return set(line.strip().lower() for line in f if line.strip())

def strip_html(text):
    if not text or not isinstance(text, str):
        return ""
    return re.sub(r"<[^>]+>", " ", text).strip()

def get_anchor_text(links):
    if not isinstance(links, (list, np.ndarray)):
        return ""
    return " ".join(
        str(l.get("anchor_text", "")) for l in links
        if isinstance(l, dict) and l.get("anchor_text")
    )

def compute_entropy(words):
    if not words:
        return 0.0
    counts = Counter(words)
    total = len(words)
    ent = -sum((c / total) * math.log2(c / total) for c in counts.values())
    return ent
   
def extract_features(docs_df, stopwords):
    df = docs_df.copy()
    df["docno"] = df["id"].astype(str)

    raw_html  = df["main_content"].fillna("")
    vis_text  = raw_html.apply(strip_html)
    vis_words = vis_text.str.lower().str.split()

    df["numVisTerms"]   = vis_words.str.len().fillna(0)
    df["numTitleTerms"] = df["title"].fillna("").str.split().str.len()

    df["avgTermLen"] = vis_words.apply(
        lambda ws: float(np.mean([len(w) for w in ws])) if ws else 0.0
    )
    df["entropy"] = vis_words.apply(compute_entropy)

    df["fracStops"] = vis_words.apply(
        lambda ws: sum(1 for w in ws if w in stopwords) / max(len(ws), 1)
        if ws else 0.0
    )
    df["stopCover"] = vis_words.apply(
        lambda ws: len(set(ws) & stopwords) / max(len(stopwords), 1)
        if ws else 0.0
    )

    anchor_words = df["outgoing_links"].apply(
        lambda links: get_anchor_text(links).split()
    )
    df["numAnchorWords"] = anchor_words.str.len().fillna(0)
    df["fracAnchorText"] = df.apply(
        lambda r: r["numAnchorWords"] / max(r["numVisTerms"], 1), axis=1
    )
    df["fracVisText"] = df.apply(
        lambda r: len(strip_html(r["main_content"])) / max(len(str(r["main_content"])), 1),
        axis=1
    )
    df["urlDepth"] = df["url_path"].fillna("").apply(
        lambda p: max(p.count("/") - 1, 0)
    )
    df["numOutLinks"] = df["outgoing_links"].apply(
        lambda x: len(x) if isinstance(x, (list, np.ndarray)) else 0
    )

    # Metadata, taken over from OWI features, even if some of them are mostly empty for WT10g docs
    df["hasDescription"]    = df["description"].notna().astype(float)
    df["descriptionLen"]    = df["description"].fillna("").str.split().str.len()
    df["hasAuthor"]         = df["author"].notna().astype(float)
    df["hasKeywords"]       = df["keywords"].notna().astype(float)
    df["hasSchemaMetadata"] = df["schema_metadata"].notna().astype(float)
    df["hasOpenGraph"]      = df["opengraph"].notna().astype(float)
    df["hasCurlieLabel"]    = df["curlielabels"].apply(
        lambda x: 1.0 if isinstance(x, (list, np.ndarray)) and len(x) > 0 else 0.0
    )
    df["isGenAI"]       = df["ows_genai"].fillna(False).astype(float)
    df["numImageLinks"] = df["image_links"].apply(
        lambda x: len(x) if isinstance(x, (list, np.ndarray)) else 0
    )
    df["isValid"] = df["valid"].fillna(False).astype(float)

    feature_cols = [ "numVisTerms", "numTitleTerms", "avgTermLen", "entropy",
        "fracStops", "stopCover", "fracAnchorText", "fracVisText", "urlDepth", "numOutLinks", "hasDescription", "descriptionLen", "hasAuthor", "hasKeywords",
        "hasSchemaMetadata", "hasOpenGraph", "hasCurlieLabel", "isGenAI", "numImageLinks", "isValid",
    ]

    return df[["docno"] + feature_cols]


# WT10g to OWI format
def wt10g_to_df(docs: list) -> pd.DataFrame:

    rows = []
    for doc in docs:
        html = doc.get("html", "") or ""
        url  = doc.get("url",  "") or ""

        t = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
        title = strip_html(t.group(1)).strip() if t else None

        outgoing_links = [
            {"anchor_text": strip_html(a).strip()}
            for a in re.findall(r"<a\b[^>]*>(.*?)</a>", html, re.I | re.S)
        ]

        url_path = urlparse(url).path if url else ""

        def get_meta(name):
            m = re.search(
                rf'<meta[^>]+name\s*=\s*["\']?{name}["\']?[^>]+content\s*=\s*["\']([^"\']*)["\']',
                html, re.I
            ) or re.search(
                rf'<meta[^>]+content\s*=\s*["\']([^"\']*)["\'][^>]+name\s*=\s*["\']?{name}["\']?',
                html, re.I
            )
            return m.group(1).strip() if m else None

        og     = re.search(r'<meta[^>]+property\s*=\s*["\']?og:', html, re.I)
        schema = re.search(r'<script[^>]+type\s*=\s*["\']application/ld\+json["\']', html, re.I)
        image_links = re.findall(r'<img\b[^>]+src\s*=\s*["\']([^"\']+)["\']', html, re.I)

        rows.append({
            "id":              doc["docno"],
            "main_content":    html,
            "title":           title,
            "outgoing_links":  outgoing_links,
            "url_path":        url_path,
            "description":     get_meta("description"),
            "author":          get_meta("author"),
            "keywords":        get_meta("keywords"),
            "schema_metadata": schema.group(0) if schema else None,
            "opengraph":       og.group(0) if og else None,
            "image_links":     image_links,
            "curlielabels":    [],
            "ows_genai":       False,
            "valid":           True,
        })

    return pd.DataFrame(rows)