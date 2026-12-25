# TRM-ADVF

This directory contains the publishable core implementation of the TRM-ADVF model, organized in the same flat style as the original P2T3 `Main` implementation.

## Contents

- `main(finetuning).py`: main fine-tuning entry point
- `taskbias_projection_model.py`: TRM-ADVF projection model
- `taskbias_projection_dataset.py` / `taskbias_projection_collator.py`: data pipeline
- `asd_projection_debias.py` and `evidence_readout.py`: lexical debiasing and evidence readout
- `taskrumor_lexicon.py`: lexicon runtime
- `model.py`, `word2vec.py`, `sort.py`, `utils.py`, `infomax.py`: required P2T3 support code

The model uses configurable dataset, lexicon, output, logging, cache, and checkpoint directories. These paths can be specified through the corresponding command-line arguments, including `--data_root`, `--asd_lexicon_dir`, and `--evidence_lexicon_dir`.

The repository provides the complete implementation of the TRM-ADVF model, including data processing, lexicon-guided debiasing, adaptive gating, evidence readout, and fine-tuning.
