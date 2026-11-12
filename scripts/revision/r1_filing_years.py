"""
Granted patents by filing year, to quantify the right-truncation of the
pseudo-prospective test window: the corpus contains granted patents only,
so recent filing years are incomplete in the snapshot.
Output: output/results_r1/filing_year_counts.csv
"""

from __future__ import annotations

import os

import pandas as pd

from r1_common import DATA_RAW, RES, log


def main():
    p = pd.read_csv(os.path.join(DATA_RAW, "patents.csv"), usecols=["appln_id", "filing_year"], low_memory=False)
    c = p.groupby("filing_year").size().rename("n_patents").reset_index()
    c = c[(c.filing_year >= 1976) & (c.filing_year <= 2024)]
    c.to_csv(os.path.join(RES, "filing_year_counts.csv"), index=False, encoding="utf-8")
    s = c.set_index("filing_year")["n_patents"]
    log(f"2016-2018: {int(s.loc[2016:2018].sum()):,}; 2021-2023: {int(s.loc[2021:2023].sum()):,}")


if __name__ == "__main__":
    main()
