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
## Experimental Setup

**Entry script.** Use `main/main(finetuning).py` to train and evaluate the model.

**Experimental configuration.** The following Weibo example uses a batch size and an effective batch size of 16, a learning rate of `5e-5`, and 100 training epochs. Run it from the repository root.

```powershell
python "main/main(finetuning).py" --dataset Weibo --data_root "D:\path\to\data" --asd_lexicon_dir "D:\path\to\runtime_lexicons" --split 802 --seed 20260709 --ft_runs 5 --ft_batch_size 16 --ft_acc_batch_size 16 --ft_lr 5e-5 --ft_num_epochs 100
```

Replace the paths with your local paths. The runtime lexicon directory must contain `anchor/`, `score/`, and `cap/`.

**Data partition.** The `802` setting uses `main/sort.py` to generate an 80:20 train–test split with partition seed `1234`. The five runs for each dataset share the same split.

**Training seeds.** `--seed 20260709 --ft_runs 5` uses five consecutive training seeds, from `20260709` through `20260713`.
