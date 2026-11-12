"""
Shared definitions for the revision experiments (R1 = first revision round).

Domain definitions, data windows and I/O helpers used by every r1_* script.
The eleven evaluation domains and their CPC subclass prefixes replicate the
regime-stratified selection of the original pipeline (config.yaml); the
patent window (filing years 2005-2022) and the quantum-computing exclusion
prefixes are those used when the original domain networks were built.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))                  # repository root
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

DATA_RAW = os.path.join(ROOT, "data", "raw")
GRAPHS = os.path.join(ROOT, "output", "graphs")
RES = os.path.join(ROOT, "output", "results_r1")
SCORES = os.path.join(ROOT, "output", "scores_r1")
os.makedirs(RES, exist_ok=True)
os.makedirs(SCORES, exist_ok=True)

# label -> CPC prefixes (matched against the 4-character subclass string,
# so "C08" matches every C08x subclass)
DOMAINS: dict[str, tuple[str, ...]] = {
    "semiconductor_devices": ("H01L",),
    "displays": ("H10K", "G09G"),
    "wired_transmission": ("H04L", "H04B"),
    "general_computing": ("G06F",),
    "biopharmaceuticals": ("A61K",),
    "genetic_engineering": ("C12N",),
    "polymer_materials": ("C08",),
    "optics_photonics": ("G02B", "G02F"),
    "secondary_batteries": ("H01M",),
    "medical_devices": ("A61B",),
    "drilling_mining": ("E21B",),
}
DOMAIN_EN = {
    "semiconductor_devices": "Semiconductor devices", "displays": "Displays",
    "wired_transmission": "Wired transmission", "general_computing": "General computing",
    "biopharmaceuticals": "Biopharmaceuticals", "genetic_engineering": "Genetic engineering",
    "polymer_materials": "Polymer materials", "optics_photonics": "Optics/photonics",
    "secondary_batteries": "Secondary batteries", "medical_devices": "Medical devices",
    "drilling_mining": "Drilling/mining",
}
EXCLUSION = ["G06N10", "H10N60", "B82Y10"]      # quantum-computing hold-out
YEAR_MIN, YEAR_MAX = 2005, 2022
CUT, VAL_UNTIL, TEST_UNTIL = 2012, 2015, 2018
MIN_SUPPORT = 3
SEEDS = [42, 43, 44, 45, 46]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cpc_base() -> pd.DataFrame:
    """Patent-level CPC table (appln_id, cpc_code, group, subclass, year)
    over the domain window, with the exclusion prefixes applied, exactly as
    the original domain networks were built."""
    from graph_build_v1 import load_base
    return load_base(DATA_RAW, EXCLUSION, YEAR_MIN, YEAR_MAX)


def domain_ids(cpc: pd.DataFrame, prefixes: tuple[str, ...]) -> set:
    return set(cpc.loc[cpc["subclass"].str.startswith(prefixes), "appln_id"])


def graph_from_train_edges(tr: pd.DataFrame, label: str,
                           drop_pairs: set | None = None,
                           drop_node_prefixes: tuple[str, ...] | None = None) -> dict:
    """Build the training-graph dictionary used by the model code from a
    train-edge table (src, dst[, weight]); optionally drop named pairs
    (pair-level purge) and/or every node whose CPC code starts with one of
    `drop_node_prefixes` (e.g. ICT classes). Evaluation arrays are left empty."""
    if drop_pairs:
        keep = ~pd.Series(list(zip(tr["src"], tr["dst"]))).isin(drop_pairs).values
        tr = tr[keep]
    if drop_node_prefixes:
        keep = ~(tr["src"].str.startswith(drop_node_prefixes)
                 | tr["dst"].str.startswith(drop_node_prefixes))
        tr = tr[keep.values]
    nodes = sorted(set(tr["src"]) | set(tr["dst"]))
    idx = {n: i for i, n in enumerate(nodes)}
    r = tr["src"].map(idx).values
    c = tr["dst"].map(idx).values
    n = len(nodes)
    A = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    empty = np.zeros((0, 2), dtype=int)
    return {"label": label, "A": A, "n": n, "idx": idx, "_cache": {},
            "val_pos": empty, "val_neg": empty,
            "test_pos": empty, "test_neg": empty}


def load_train_only(path: str, label: str, drop_pairs: set | None = None,
                    drop_node_prefixes: tuple[str, ...] | None = None) -> dict:
    tr = pd.read_csv(os.path.join(path, "train_edges.csv"), dtype={"src": str, "dst": str})
    return graph_from_train_edges(tr, label, drop_pairs, drop_node_prefixes)


ICT_PREFIXES = ("G06", "H04")   # computing and electric communication classes


def named_pairs(path: str, name: str) -> set:
    """Set of (src, dst) name pairs from a split file."""
    p = pd.read_csv(os.path.join(path, f"{name}.csv"), dtype={"src": str, "dst": str})
    return set(zip(p["src"], p["dst"]))


# ------------------------------------------------------------------ pair-feature cache
# semantic_v1.semantic_pair_features() stores the co-occurrence vectors of a graph in
# g["_sem"]. The training functions work on a shallow copy of the graph in which only the
# adjacency is replaced by the message-passing adjacency (85% of the training edges). A
# cache filled earlier from the full training adjacency, by scoring, is inherited by that
# copy, and the context-similarity feature of the training pairs is then computed from a
# network that contains the edges held out as supervision positives. The wrapper below
# ties the cache to the adjacency it was computed from and recomputes it for any other
# adjacency. Every r1_* script imports this module before semantic_v1, so all of them use
# the corrected function; r1_cache_check.py measures the effect of the correction.
import semantic_v1 as _sv                                                    # noqa: E402

_spf_original = _sv.semantic_pair_features


def semantic_pair_features(g: dict, pairs, cache_key: str = "_sem"):
    cache = g.get(cache_key)
    if cache is not None and cache.get("_A") is not g["A"]:
        g[cache_key] = {}            # rebinding the key leaves the cache of the original object untouched
    out = _spf_original(g, pairs, cache_key)
    if cache_key in g:
        g[cache_key]["_A"] = g["A"]
    return out


_sv.semantic_pair_features = semantic_pair_features
