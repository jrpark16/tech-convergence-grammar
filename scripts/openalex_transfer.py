"""Patents-to-science transfer on OpenAlex concept co-occurrence networks (collection + evaluation)."""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import (  # noqa: E402
    rollback_split_v2, load_domain, train_domain, evaluate,
    heuristic_baselines)

CACHE = os.path.join(ROOT, "data", "openalex_works.parquet")
OUT_ROOT = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results")
YEARS = range(2005, 2024)
PER_YEAR = 10000
PER_PAGE = 200
MAILTO = "jrpark16@etri.re.kr"
SEEDS = [42, 43, 44]
EPOCHS = 300


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch_year(year: int) -> list[dict]:
    rows = []
    pages = PER_YEAR // PER_PAGE
    for page in range(1, pages + 1):
        q = urllib.parse.urlencode({
            "filter": f"publication_year:{year}",
            "sample": PER_YEAR, "seed": 42, "page": page,
            "per-page": PER_PAGE, "select": "id,publication_year,concepts",
            "mailto": MAILTO})
        url = f"https://api.openalex.org/works?{q}"
        for attempt in range(8):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    d = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                if attempt == 7:
                    raise
                time.sleep(45 * (attempt + 1) if e.code == 429
                           else 5 * (attempt + 1))
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(5 * (attempt + 1))
        for w in d.get("results", []):
            cs = [c["display_name"] for c in w.get("concepts", [])
                  if c.get("level", 0) >= 1
                  and float(c.get("score", 0)) >= 0.4][:20]
            if len(cs) >= 2:
                rows.append({"year": year, "concepts": cs})
        time.sleep(0.35)
    log(f"  {year}: kept {len(rows):,} works")
    return rows


def collect() -> pd.DataFrame:
    """  + 4-   (    )."""
    from concurrent.futures import ThreadPoolExecutor

    if os.path.exists(CACHE):
        log("using cache")
        return pd.read_parquet(CACHE)
    ydir = os.path.join(ROOT, "data", "openalex_years")
    os.makedirs(ydir, exist_ok=True)

    def one(y: int):
        yp = os.path.join(ydir, f"{y}.parquet")
        if os.path.exists(yp):
            log(f"  {y}: cached")
            return
        df = pd.DataFrame(fetch_year(y))
        df.to_parquet(yp)

    todo = [y for y in YEARS
            if not os.path.exists(os.path.join(ydir, f"{y}.parquet"))]
    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(one, todo))

    df = pd.concat([pd.read_parquet(os.path.join(ydir, f"{y}.parquet"))
                    for y in YEARS], ignore_index=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    df.to_parquet(CACHE)
    return df


def main():
    os.makedirs(RES, exist_ok=True)
    df = collect()
    log(f"works total: {len(df):,}")

    rows = []
    for year, concepts in zip(df["year"], df["concepts"]):
        gs = sorted(set(concepts))
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                rows.append((year, gs[i], gs[j]))
    e = (pd.DataFrame(rows, columns=["year", "src", "dst"])
         .groupby(["year", "src", "dst"]).size().reset_index(name="weight"))
    lab = "openalex_concepts"
    d = os.path.join(OUT_ROOT, lab)
    os.makedirs(d, exist_ok=True)
    e.to_csv(f"{d}/edges_yearly.csv", index=False, encoding="utf-8-sig")
    s = rollback_split_v2(e, lab, OUT_ROOT, cut=2018, val_until=2020,
                          test_until=2023)
    log(f"split: {s}")

    g_sci = load_domain(OUT_ROOT, lab)
    g_full = load_domain(OUT_ROOT, "full_cpc_v2")
    h = heuristic_baselines(g_sci, "test")
    res = []
    for seed in SEEDS:
        m = train_domain(g_full, epochs=EPOCHS, seed=seed)
        zs = evaluate(m, g_sci, "test")
        m_sp = train_domain(g_sci, epochs=EPOCHS, seed=seed)
        sp = evaluate(m_sp, g_sci, "test")
        rev = evaluate(m_sp, g_full, "test")
        res.append({"seed": seed, "patent_to_science_AUC": zs["auc"],
                    "science_specialist_AUC": sp["auc"],
                    "science_to_patent_AUC": rev["auc"]})
        log(f"seed={seed}: pat→sci={zs['auc']:.4f} "
            f"sci-spec={sp['auc']:.4f} sci→pat={rev['auc']:.4f}")
    out = pd.DataFrame(res)
    summary = out.drop(columns="seed").agg(["mean", "std"]).T
    summary.columns = ["mean", "sd"]
    for k, v in h.items():
        summary.loc[f"science_heur_{k}", "mean"] = v
    summary.to_csv(f"{RES}/openalex_transfer.csv", encoding="utf-8-sig")
    out.to_csv(f"{RES}/openalex_transfer_raw.csv", index=False,
               encoding="utf-8-sig")
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
