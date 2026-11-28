# connectome/

FlyWire snapshot 783 data extraction and structural analysis for the **LPLC2 + LC4 → Giant Fiber** looming pathway:

- `build_subgraph.py` — Filters raw FlyWire tables into `data/subgraph_v783/` (`nodes.csv`, `edges.csv`, `summary.json`).
- `analyze_subgraph.py` — Synapse weight distributions, top-10% concentration, threshold sweeps; writes `analysis.json` and `notebooks/figures/subgraph_weights.png`.
- `asymmetry_check.py` — Measures left vs right Giant Fiber input asymmetry (832 vs 1,053 synapses); writes `asymmetry.json`.
- `probe_receptive_fields.py` — Extracts lobula synapse centroids (`receptive_fields.csv`) and split-half reliability figures.

`data/raw/` holds the large downloaded FlyWire feather/TSV tables (gitignored). Processed outputs in `data/subgraph_v783/` are tracked in Git.
