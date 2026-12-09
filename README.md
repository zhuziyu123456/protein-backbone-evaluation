# Protein backbone evaluation

Ramachandran analysis workflow for preprocessed multi-frame protein backbones.
This repository contains an analysis script, not a protein generation model.

## Scope

- Calls `phenix.ramalyze` from a separately installed Phenix distribution.
- Parses residue-level phi/psi and Favored/Allowed/OUTLIER classifications.
- Summarizes pooled observations and per-frame statistics.
- Produces full/compact Ramachandran plots and five per-region panels.
- Exports frame/residue records, outlier amino-acid composition and summary CSVs.

TM-score, GDT-TS, lDDT, diversity evaluation, and generation-model training are
not implemented in this script. No original research structures or unpublished
manuscript are included.

## Dependencies and setup

Install Python dependencies from `requirements.txt`. Install Phenix separately
and make `phenix.ramalyze` available. Obtain its `rotarama_data` directory from
your own installation; no Phenix binaries or reference data are redistributed.

```sh
python -m pip install -r requirements.txt
python rama_pipeline.py /path/to/input.pdb sample \
  --chem-data-dir /path/to/phenix/chem_data/rotarama_data \
  --out-dir results --keep-raw
```

Alternatively set `PHENIX_ROTARAMA_DATA`. Use `--phenix-cmd` for a custom
executable. Output paths are relative to `--out-dir`.

## Input assumptions and interpretation

Frames are detected when parsed residue numbers decrease. Inputs must be
preprocessed into single-chain, monotonically numbered frame blocks with
numbering resets. Multi-chain PDBs, insertion codes, negative residue numbers,
and arbitrary MODEL/ENDMDL layouts are not generally supported. The parser
skips lines that do not match its expected Phenix text format: inspect the
retained raw text and compare record counts before relying on results.

Pooled residue observations are not independent protein counts. Frame-level
rates and pooled rates can differ. The script's outlier <2% pass rule is a local
analysis setting, not a universal structural-quality standard. Cis/trans Pro
are combined into the script's Pro category and reference plotting convention;
use authoritative Phenix classification and inspect unusual inputs separately.
Ramachandran quality alone does not establish stability, function, diversity,
or superiority to another generator.

## Validation and provenance

`python tests/test_core.py` runs synthetic parser/statistics checks using NumPy
without invoking Phenix or producing biological results. A full Phenix/PDB
end-to-end run was not performed for this release candidate.

`PROVENANCE.txt` identifies the supplied source by SHA-256 and describes the
portable-configuration edits. Research result screenshots and private paths are
excluded. The scientific parsing, frame assumptions and plotting logic are
retained; portability edits do not reproduce or validate previous outputs.

## Reuse

Public visibility does not itself grant a software reuse license. A license
has not been selected; contact the repository owner before redistribution.
