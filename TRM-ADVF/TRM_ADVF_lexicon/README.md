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

## Running the Selectors

All paths should be supplied through the local environment. The Chinese entry 
point accepts `--source_dirs`, `--train_raw_dir`, and `--output_dir`. The English
entry point accepts `--external_source_dir`, `--corpus_dirs`, `--glove_path`,
and `--output_dir`.

The selectors use the supplied lexical resources and corpus directories as inputs
and write the generated lexicons to `--output_dir`. Logs, checkpoints, and intermediate
files are stored according to the configured output paths.

The six text files are the final scoring lexicons. Anchor and evidence-cap files are
runtime files generated when required by the selected configuration.
