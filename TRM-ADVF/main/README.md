# TRM-ADVF

This directory contains the publishable core implementation of the TRM-ADVF model, organized in the same flat style as the original P2T3 `Main` implementation.

## Contents

- `main(finetuning).py`: main fine-tuning entry point
- `taskbias_projection_model.py`: TRM-ADVF projection model
- `taskbias_projection_dataset.py` / `taskbias_projection_collator.py`: data pipeline
- `asd_projection_debias.py` and `evidence_readout.py`: lexical debiasing and evidence readout
- `taskrumor_lexicon.py`: lexicon runtime
- `model.py`, `word2vec.py`, `sort.py`, `utils.py`, `infomax.py`: required P2T3 support code

All machine-specific data, lexicon, output, log, cache, and checkpoint paths have been removed from the defaults. Provide them explicitly on the server, for example with `--data_root`, `--asd_lexicon_dir`, and `--evidence_lexicon_dir`.

This is a code-only release skeleton. Datasets, lexicons, pretrained weights, logs, and experiment outputs are intentionally not included.
