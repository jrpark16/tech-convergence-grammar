# Transferable structural regularities in technological convergence forecasting across domains with an identity-free graph model

Code accompanying the manuscript *"Transferable structural regularities in
technological convergence forecasting across domains with an identity-free graph
model"* (Jungryeol Park, ETRI), first submitted under the title *"A universal
grammar of technological convergence"*. The pipeline pre-trains an
identity-free graph model on USPTO co-classification networks and
measures its transfer, without retraining, across technology domains, historical
eras, classification systems, patent jurisdictions, the scientific
literature, and non-knowledge control networks.

The experiments of the first submission run on a single CPU workstation; the
revision experiments use a GPU when one is available.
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

## Revision 1 experiments (scripts/revision)

The revision adds target-purged leave-one-domain-out transfer, paired
non-inferiority statistics (resampling test pairs and training seeds),
benchmark decompositions, an index-based supervised learner in-domain and
in transfer, an augmented recipe, ICT robustness checks under two
definitions, a thin-record experiment, an era experiment under both
negative regimes, a protocol-aligned pseudo-prospective hold-out with one
positive set, and an extended non-knowledge control set. Domain definitions
(CPC prefixes) are in `scripts/revision/r1_common.py`; the overlap tables
and all result tables of the revision are in `results_r1/`. The revision
scripts use a GPU when one is available and otherwise run on CPU.

**Correction made in revision 1.** `src/semantic_v1.py` caches the
co-occurrence vectors behind the context-similarity pair feature in the
graph object. Training works on a shallow copy of the graph whose adjacency
is the message-passing adjacency (85% of the training edges), so a cache
filled earlier from the full training adjacency was inherited by that copy,
and the feature of the supervision pairs was computed from a network that
contained their own links. Models trained on a re-used graph object lost
between one and two AUC points. `scripts/revision/r1_common.py` replaces the
function with a version that ties the cache to the adjacency it was computed
from; every revision script imports it first. `r1_cache_check.py` measures
the effect (`results_r1/cache_check.csv`). The scripts of the first
submission under `scripts/` are kept as submitted and still contain the
uncorrected behaviour for the pair-feature recipe.

```
python scripts/revision/r1_build_purged.py        # overlap audit + purged pre-training networks
python scripts/revision/r1_lodo.py                # specialist / joint / held-out / purged variants, 5 seeds, pair scores
python scripts/revision/r1_spec_budget.py         # specialists trained for 400 and 1,200 epochs
python scripts/revision/r1_placebo.py             # placebo purge (random patents removed)
python scripts/revision/r1_cache_check.py         # effect of the pair-feature cache correction
python scripts/revision/r1_repeat_runs.py         # run-to-run variation of the displays specialist
python scripts/revision/r1_struct_purged.py       # structure-only models under the purge; structural recipe
python scripts/revision/r1_text_benchmark.py      # CPC-title semantic benchmarks (needs data/CPCTitleList.zip)
python scripts/revision/r1_gbm.py                 # index-based supervised learner, in-domain
python scripts/revision/r1_gbm_transfer.py        # index-based learner pre-trained under the purge
python scripts/revision/r1_aug.py                 # augmented recipe (main recipe + rank-normalised indices)
python scripts/revision/r1_idrich.py              # identity-rich specialists, 5 seeds
python scripts/revision/r1_ict.py                 # ICT prevalence (core definition)
python scripts/revision/r1_ict_broad.py           # broad-ICT exclusion and prevalence
python scripts/revision/r1_thin.py                # thin-record experiment
python scripts/revision/r1_lodo_analysis.py       # paired bootstrap, non-inferiority, strata
python scripts/revision/r1_era.py                 # era experiment, both recipes, both negative regimes
python scripts/revision/r1_prospective.py         # cutoff 2017 hold-out: full-candidate scores
python scripts/revision/r1_prospective_v2.py      # one positive set for both metric families; portfolio model
python scripts/revision/r1_filing_years.py        # granted patents by filing year (right-truncation of the test window)
python scripts/revision/r1_prospective_analysis.py
python scripts/revision/r1_operationalization.py  # persistence of new co-classifications
python scripts/revision/r1_controls.py            # extended SNAP controls + network property table
python scripts/revision/r1_office_properties.py   # properties of the patent-office networks; science network at its own cutoff; recurrence of the full network
python scripts/revision/r1_residual_overlap.py    # overlap that remains after the patent purge
python scripts/revision/r1_clustering_ties.py     # share of nodes with zero clustering in every transfer target
python scripts/revision/r1_figures.py
```

`results_r1/network_properties_office.csv` supersedes two entries of
`results_r1/network_properties.csv`: the row of the science network, which is
split at cutoff 2018 (validation 2019-2020, test 2021-2023), and the recurrence
of the full main-group network.

Domain network directories are named `dom_<label>` with the labels of
`r1_common.DOMAINS`; purged networks are written to
`output/graphs/purged_<held-out>/dom_<other>/`.

## License

MIT (see LICENSE).

## Citation

A citation entry will be added upon publication of the manuscript.

## Contact

Jungryeol Park, Electronics and Telecommunications Research Institute
(ETRI), Republic of Korea. jrpark16@etri.re.kr
