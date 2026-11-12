"""
Benchmarks that incorporate technological semantics from CPC titles.

A fifth pair-level feature is added to the four used by the main recipe: the
cosine similarity between sentence embeddings of the two classes' CPC titles
(subclass title + main-group title; all-MiniLM-L6-v2, run offline), rank
normalised within each graph like the co-occurrence cosine. Models trained
and scored on the same leave-one-domain-out tasks as r1_lodo.py:

  SEM_TEXT      pair features only (taxonomy flags, co-occurrence cosine,
                title cosine), no GNN          -- a semantic specialist
  SPEC_TEXT     structural GNN + five pair features, in-domain specialist
  LODO_PP2_TEXT the same recipe pre-trained on the ten other networks under
                patent- plus pair-level target purge

Scores go to output/scores_r1/lodo/<D>_<model>_s<seed>.npz so that
r1_lodo_analysis.py can include them.
"""

from __future__ import annotations

import io
import os
import time
import zipfile

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch

from r1_common import DOMAINS, GRAPHS, RES, SCORES, SEEDS, log, load_train_only, named_pairs  # adds src to sys.path
import semantic_v1
from transfer_v1 import load_domain, structural_features, _norm_adj, DEVICE
from semantic_v1 import HybridLP, semantic_pair_features as _sem4
from r1_lodo import degmatch_negs, auc, append_row, EPOCHS, EPOCHS_MULTI

TITLES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "CPCTitleList.zip")
SDIR = os.path.join(SCORES, "lodo")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_titles() -> dict:
    sub, grp = {}, {}
    with zipfile.ZipFile(TITLES) as z:
        for name in z.namelist():
            if not name.lower().endswith(".txt"):
                continue
            for line in io.TextIOWrapper(z.open(name), encoding="utf-8", errors="ignore"):
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                code, title = parts[0].strip(), parts[2].strip()
                if len(code) == 4 and "/" not in code:
                    sub[code] = title
                elif code.endswith("/00"):
                    grp[code[:-3]] = title
    return {"sub": sub, "grp": grp}


_EMB = {}


def title_vectors(names: np.ndarray) -> np.ndarray:
    """Unit-norm title embeddings for an array of main-group codes (cached)."""
    from sentence_transformers import SentenceTransformer
    if "model" not in _EMB:
        _EMB["model"] = SentenceTransformer(MODEL_NAME, device=DEVICE)
        _EMB["titles"] = load_titles()
        _EMB["cache"] = {}
    t = _EMB["titles"]
    todo = [n for n in names if n not in _EMB["cache"]]
    if todo:
        texts = [f"{t['sub'].get(n[:4], '')}. {t['grp'].get(n, '')}".strip(". ") or n for n in todo]
        vecs = _EMB["model"].encode(texts, batch_size=256, normalize_embeddings=True,
                                    show_progress_bar=False)
        for n, v in zip(todo, vecs):
            _EMB["cache"][n] = v.astype(np.float32)
    return np.stack([_EMB["cache"][n] for n in names])


def semantic_pair_features_text(g: dict, pairs: np.ndarray, cache_key: str = "_sem") -> np.ndarray:
    base = _sem4(g, pairs, cache_key)
    if len(pairs) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    cache = g[cache_key]
    if "tvecs" not in cache:
        cache["tvecs"] = title_vectors(cache["names"])
        rng = np.random.default_rng(1)
        m = min(20000, g["n"] * 5)
        s = rng.integers(0, g["n"], size=(m, 2))
        cache["tref"] = np.sort((cache["tvecs"][s[:, 0]] * cache["tvecs"][s[:, 1]]).sum(1))
    V, ref = cache["tvecs"], cache["tref"]
    cos = (V[pairs[:, 0]] * V[pairs[:, 1]]).sum(1)
    rank = (np.searchsorted(ref, cos) / max(len(ref), 1)).astype(np.float32)
    return np.c_[base, rank].astype(np.float32)


class HybridLP5(HybridLP):
    def __init__(self, in_dim=6, hid=64, out=32, n_sem=4, use_struct=True, use_sem=True):
        super().__init__(in_dim, hid, out, 5, use_struct, use_sem)


# route the model code through the five-feature versions
semantic_v1.semantic_pair_features = semantic_pair_features_text
semantic_v1.HybridLP = HybridLP5
from semantic_v1 import train_condition, train_multi_condition  # noqa: E402  (after patch)


@torch.no_grad()
def score_pairs(model, g: dict, arr: np.ndarray) -> np.ndarray:
    cache = g.setdefault("_cache", {})
    if model.use_struct and "x" not in cache:
        cache["x"] = torch.tensor(structural_features(g["A"])).to(DEVICE)
        cache["P"] = _norm_adj(g["A"])
    model.eval()
    h = model.encode(cache.get("x"), cache.get("P")) if model.use_struct else None
    sem = torch.tensor(semantic_pair_features_text(g, arr)).to(DEVICE) if model.use_sem else None
    return model.score(h, torch.tensor(arr, dtype=torch.long).to(DEVICE), sem).cpu().numpy().astype(np.float32)


def main():
    labs = list(DOMAINS)
    doms = {lab: load_domain(GRAPHS, f"dom_{lab}") for lab in labs}
    tasks = {lab: {"pos": g["test_pos"], "neg_rand": g["test_neg"], "neg_deg": degmatch_negs(g)}
             for lab, g in doms.items()}
    purge_pairs = {lab: named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_val_pos")
                   | named_pairs(os.path.join(GRAPHS, f"dom_{lab}"), "split_test_pos") for lab in labs}

    def done(lab, model, seed):
        return os.path.exists(os.path.join(SDIR, f"{lab}_{model}_s{seed}.npz"))

    for seed in SEEDS:
        t0 = time.time()
        for lab in labs:
            g, t = doms[lab], tasks[lab]
            others = [o for o in labs if o != lab]
            specs = [("SEM_TEXT", lambda: train_condition(g, "SEM", "T2", epochs=EPOCHS, seed=seed)),
                     ("SPEC_TEXT", lambda: train_condition(g, "BOTH", "T2", epochs=EPOCHS, seed=seed)),
                     ("LODO_PP2_TEXT", lambda: train_multi_condition(
                         [load_train_only(os.path.join(GRAPHS, f"purged_{lab}", f"dom_{o}"), o,
                                          drop_pairs=purge_pairs[lab]) for o in others],
                         "BOTH", "T2", epochs=EPOCHS_MULTI, seed=seed, balanced=True))]
            for name, fn in specs:
                if done(lab, name, seed):
                    continue
                m = fn()
                s = {k: score_pairs(m, g, t[k]) for k in ("pos", "neg_rand", "neg_deg")}
                np.savez(os.path.join(SDIR, f"{lab}_{name}_s{seed}.npz"), **s)
                for reg in ("rand", "deg"):
                    append_row({"seed": seed, "domain": lab, "model": name, "regime": reg,
                                "auc": auc(s["pos"], s[f"neg_{reg}"])})
            log(f"  seed={seed} {lab} done ({time.time() - t0:.0f}s)")
    log("all done")


if __name__ == "__main__":
    main()
