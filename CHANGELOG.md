# Changelog

## v2.1.2

- Cap `torch` below 2.16: torch 2.16 removed `torch.jit.script`, which `torch-geometric` still calls at import, so
  importing the package failed with `AttributeError: module 'torch.jit' has no attribute 'script'`. The cap will be
  lifted once a `torch-geometric` release supports torch 2.16 (haddock3 #1847).

## v2.1.1

- Graph generation is done in batches so at most `batch_size` (default 500) model graph pickles sit on disk at
  once; peak disk no longer grows with the number of models, which exhausted the filesystem on large ensembles
  (`No space left on device`). The resulting graphs are unchanged (#59).

## v2.1.0

- Models of an ensemble with `REMARK ... MODEL <n> FROM <name>` lines (e.g. HADDOCK) are named after them, as in DeepRank-Ab, instead of `<file>_model<i>` (#55).
- Modified amino acids whose chemistry is conserved (MSE, SEC, HSD/HSE/HSP/HID/HIE/HIP, CYX, MLY/M3L/MLZ, HYP) are converted to their parent residue, so they are no longer "X" for ESM-2 and missing from the graph (#47).

## v2.0.2

- Refactor `main()` to ease the use as a library. Divided the command line interface entry point `main()` into two functions: `main()` -> `run_predictions()`. The first one (`main()`) reads the command line arguments from the user, and gives, use argparse to load it, and send it to the `run_predictions()` function ([#50](https://github.com/haddocking/deeprank-gnn-esm/pull/50)).
- Python 3.9 is no longer supported; deeprank-gnn-esm now requires Python 3.10 to 3.14 ([#50](https://github.com/haddocking/deeprank-gnn-esm/pull/50)).

## v2.0.1

- Chain pairs without interface are reported as `NA` instead of crashing the run; `GNN_esm_prediction_summary.csv` is returned, with the mean, standard deviation and minimum fnat per model; waters, ions and ligands are removed from the input, as they changed the ESM embeddings and thus the predictions ([#38](https://github.com/haddocking/deeprank-gnn-esm/issues/38)).
