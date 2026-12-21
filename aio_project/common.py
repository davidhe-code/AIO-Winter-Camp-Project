# 2. common.py: shared helpers (load, join posts, embed, score)
import pandas as pd

def load_accounts(file="data_clean.csv"):
    """Return train, val and test tables with one row per account. Column posts holds its posts in order."""
    df = pd.read_csv(file).sort_values(["account_id", "msg_index"])
    keep = ["account_id", "prompt_id", "generator", "intent", "concealment", "tone",
            "topic", "persona", "target", "prompt", "split"]
    acc = df.groupby(keep, as_index=False, dropna=False).text.agg(list).rename(columns={"text": "posts"})
    return [acc[acc.split == s].reset_index(drop=True) for s in ("train", "val", "test")]

def posts_text(posts, n=10):
    """The first n posts joined into one string, the input format for the detectors."""
    return " || ".join(posts[:n])

def bullet_list(posts, n=10):
    return "\n".join("- " + p for p in posts[:n])

_embedder = None
def embed(texts):
    """Turn texts into meaning vectors of length 1, so a dot product is the cosine similarity."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _embedder.encode(list(texts), normalize_embeddings=True, batch_size=64)

def score(name, preds, test, seconds=None):
    """preds: a table with columns account_id, N (posts read) and recovered (the recovered prompt).
    Adds the true prompt and the similarity of the two, saves pred_<name>.csv, and updates results.csv."""
    p = preds.merge(test[["account_id", "prompt", "concealment", "generator"]], on="account_id")
    p["similarity"] = (embed(p.recovered) * embed(p.prompt)).sum(axis=1).round(4)
    p.to_csv(f"pred_{name}.csv", index=False)
    rows = []
    for N, g in p.groupby("N"):
        row = {"method": name, "N": N, "similarity": g.similarity.mean()}
        for level in ["overt", "subtle", "hidden"]:
            row[f"sim_{level}"] = g[g.concealment == level].similarity.mean()
        if seconds is not None:
            row["sec_per_account"] = seconds / len(p)
        rows.append(row)
    try:
        res = pd.read_csv("results.csv")
        res = res[res.method != name]
    except FileNotFoundError:
        res = pd.DataFrame()
    res = pd.concat([res, pd.DataFrame(rows)]).round(3)
    res.to_csv("results.csv", index=False)
    print(res.to_string(index=False))
