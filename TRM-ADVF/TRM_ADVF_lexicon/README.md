# TRM-ADVF Lexicon Release

This directory contains the three final language-pattern lexicons used by
TRM-ADVF and the source code for their construction and selection.

## Repository layout

```text
lexicons/
  chinese/
    shortcut.txt
    uncertainty.txt
    evidence.txt
  english/
    shortcut.txt
    uncertainty.txt
    evidence.txt
selection_rules/
  chinese/prepare_asd_chinese_lexicons.py
  english/prepare_asd_english_lexicons.py
```

The three roles are:

- `shortcut.txt`: subjective, sensational, assertive, or propagation-oriented
  expressions;
- `uncertainty.txt`: doubt, speculation, verification requests, and uncertain
  veracity expressions;
- `evidence.txt`: source, report, official statement, verification, and support
  expressions.

## Construction protocol

The selectors combine external lexical resources with the training corpus.
Candidate discovery and frequency statistics use training data only. The test
split is not opened during dictionary construction.

The Chinese selector reads multiple lexical-resource directories, normalizes
terms, assigns role membership, computes training document frequency, applies
the formal ranking and size rules, and writes deterministic role files.

The English selector is a single-file implementation with the same overall
protocol: candidate discovery from supplied external resources, Unicode and
special-character cleaning, training-corpus document-frequency statistics,
role assignment, deterministic ranking, and export. PHEME text is used only
for unlabeled coverage/frequency statistics; test labels are never read.

## Running the selectors

All paths must be supplied from the local environment. No workstation paths,
logs, checkpoints, raw datasets, or external resource files are included here.
The Chinese entry point accepts `--source_dirs`, `--train_raw_dir`, and
`--output_dir`. The English entry point accepts `--external_source_dir`,
`--corpus_dirs`, `--glove_path`, and `--output_dir`. These inputs must remain
outside the public release.

The published six text files are the final scoring lexicons. Runtime-only
anchor and evidence-cap files are not included in the three-table release.
