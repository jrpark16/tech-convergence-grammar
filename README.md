# A Universal Grammar of Technological Convergence

Code accompanying the manuscript *"A universal grammar of technological
convergence"* (Jungryeol Park, ETRI). The pipeline pre-trains an
identity-free graph model on USPTO co-classification networks and
measures its zero-shot transfer across technology domains, historical
eras, classification systems, patent jurisdictions, the scientific
literature, and non-knowledge control networks.

All experiments run on a single CPU workstation; no GPU is required.
Every number and figure in the paper is reproducible from the fixed
seeds used throughout (42-46).

## Repository structure

```
src/        core library: features, models, splits, baselines
scripts/    experiment pipeline (see run order below)
data/       input data (not distributed; see Data below)
output/     generated networks, splits, results, figures
reference/  optional reference CSVs for cross-study comparison columns
```

## Requirements

Python 3.11+ and:

```
pip install -r requirements.txt
```

## Data

No raw data are distributed with this repository. All primary sources
are public:

1. **USPTO PatentsView bulk data** (patentsview.org, now distributed
   via data.uspto.gov): download `g_patent`, `g_application` and
   `g_cpc_current`, place them under `data/patentsview/`, and build
   `data/raw/patents.csv` + `data/raw/cpc.csv` (columns:
   `appln_id,filing_year[,applicant_id]` and `appln_id,cpc_code`).
   `scripts/extract_cpc_hist.py` builds the full-history CPC table.
2. **OpenAlex** (openalex.org): collected automatically by
   `scripts/openalex_transfer.py` through the public API (seeded
   random sampling; cached under `data/openalex_years/`).
3. **SNAP temporal networks** (snap.stanford.edu/data): downloaded
   automatically by `scripts/control_nonknowledge.py`.
4. **Non-terrestrial-network patent families** (office-transfer test):
   15,431 IP5/PCT families with filing-office codes and IPC groups,
   expected at `data/ntn/master.parquet`; available from the author
   on reasonable request.

## Reproduction order

```
# 1. Networks and splits
python scripts/build_full_cpc_graph.py
python scripts/extract_cpc_hist.py
python scripts/build_full_cpc_graph.py --cpc-file data/cpc_hist.csv --out-name full_cpc_hist
python scripts/build_aux_graphs.py
python scripts/build_hist_splits.py
python scripts/build_hist_splits.py --cuts 1980,1990,2000

# 2. Main experiments
python scripts/e1_round3.py            # domain universality (dual negative regimes)
python scripts/e1_idrich.py            # identity-rich specialist control
python scripts/era_round2.py           # era invariance (seven cutoffs)
python scripts/scaling_round2.py       # section scaling (three orderings)
python scripts/run_transfer_suite.py --stages e3   # resolution transfer

# 3. Boundaries
python scripts/ntn_office_transfer.py  # cross-office / cross-taxonomy
python scripts/openalex_transfer.py    # patents-to-science
python scripts/control_nonknowledge.py # non-knowledge control

# 4. Prospective validation
python scripts/prospective.py
python scripts/prospective_hybrid.py

# 5. Figures
python scripts/make_paper_figs.py
python scripts/make_mechanism_fig.py
```

Supporting analyses: `probe_epochs.py` (training-length vs transfer),
`episodic_pretrain.py` (random-walk episodic pre-training),
`eval_fullcontext.py` (full-graph-context evaluation),
`e1_round2.py` (feature/recipe comparison).

Note: `e1_round3.py` and the figure scripts optionally join reference
columns from earlier per-domain results if CSVs are present under
`reference/`; these columns are informational and not required for the
main comparisons.

## License

MIT (see LICENSE).

## Citation

A citation entry will be added upon publication of the manuscript.

## Contact

Jungryeol Park, Electronics and Telecommunications Research Institute
(ETRI), Republic of Korea. jrpark16@etri.re.kr
