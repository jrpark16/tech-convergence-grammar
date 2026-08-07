"""Probe: effect of full-graph training length on zero-shot transfer (in-corpus fit vs cross-graph transfer)."""

from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from transfer_v1 import load_domain, train_domain, evaluate  # noqa: E402

OUT_ROOT = os.path.join(ROOT, "output", "graphs")


def main():
    g_full = load_domain(OUT_ROOT, "full_cpc_v2")
    doms = {x[4:]: load_domain(OUT_ROOT, x) for x in os.listdir(OUT_ROOT)
            if x.startswith("dom_")}
    for epochs in (300, 1000, 3000):
        t0 = time.time()
        m = train_domain(g_full, epochs=epochs, seed=42)
        aucs = [evaluate(m, g, "test")["auc"] for g in doms.values()]
        self_auc = evaluate(m, g_full, "test")["auc"]
        print(f"epochs={epochs}: self={self_auc:.4f} "
              f"E1 mean={np.mean(aucs):.4f} min={np.min(aucs):.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
