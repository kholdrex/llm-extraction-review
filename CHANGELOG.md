# Changes after the analysis plan was fixed

The plan (`PROTOCOL.md`) was written after a 40-request pilot and before the test run on 2026-10-02. The test
outputs were not changed afterwards. Changes to the analysis code:

- JSON parsing takes the text between the first `{` and the last `}`; the pilot showed that models often wrap the
  record in a label or code fence. Made before the test run.
- Additional descriptive analyses, not in the plan: kinds of error (`errors.py`), AUROC of disagreement for one to
  four samples, error rate by the probability of the least certain field, and the policy that reviews records
  flagged by the rules first and then ranks the rest by `L_field` (`R+L` in `summary.json`).
- Ties in the review ranking are broken by the same random permutation for every budget, so that the sets of
  reviewed records are nested as the budget grows.
- Figures redrawn in greyscale.
- The Ollama client raises an error when requested token log-probabilities are missing or do not match the output
  text (no stored record was affected); `xreview run` accepts `--out`.
- The pilot with fixed examples only (`results/pilot_fixed_examples_dev.jsonl`) was produced before retrieval of
  similar examples was added; the two pilot files hold the same 40 development requests before and after that
  change.
- The vote in the October summary is a plurality vote over the well-formed records among the greedy reply and the
  four samples, ties going to the earliest record (`analysis.majority`).
- Before the release of version 1.0.0: the rules-then-field ranking uses ranks instead of a large constant; the
  analysis refuses duplicate model and request pairs and missing token log-probabilities; the runner remembers
  records written in the same run and ignores a last line cut off by an interruption; models are taken from the
  output file. The published numbers are unchanged.
- An unused helper was removed from `metrics.py`. Six of the source files listed in `protocol_freeze.sha256`
  (`cli.py`, `detectors.py`, `experiment.py`, `llm.py`, `metrics.py`, `validate.py`) differ from the hashes recorded
  there. The repository has no history from before the freeze, so their frozen
  versions are not included; the released code reproduces `results/summary.json` from the stored outputs.

## 2026-11-24: exploratory reanalysis of the stored outputs

- `ADDENDUM.md` lists the analyses added on 2026-11-24, after the October analysis, their definitions and the
  contrasts with intervals. No output was regenerated; `PROTOCOL.md`, `results/raw_test.jsonl` and
  `results/summary.json` are unchanged.
- New modules: `tokens.py` (token sets and aggregations), `controls.py` (output format, finer disagreement, scores
  from the retrieved examples), `reanalysis.py` and the command `xreview reanalyze`, which writes
  `results/reanalysis.json`, `figures/token_sets.png` and `figures/errors_caught.png`.
- `stats.out_of_fold` fits the rank transform and the standardisation of a combined score on the training folds;
  `stats.cross_fitted`, which computes `C` in the October analysis, standardises on all records.

## 2026-11-25: replication on new data

- `REPLICATION_PROTOCOL.md`: the replication on SNIPS and fresh MASSIVE requests with Qwen2.5-7B and Granite 4.1 3B,
  and a format arm that adds Qwen2.5-3B and Gemma 3 4B.
- `snips.py` loads SNIPS at a pinned commit with SHA-256 checks; `replication.py` writes the manifest
  (`data/replication_manifest.json`), builds the prompt arms and runs the calls into one ledger per phase, one row
  per attempt; `replication_analysis.py` computes the analyses of the protocol and the threshold file.
  `scripts/replication_smoke.py` checks the pipeline on training utterances.
- `results/replication/gate.jsonl` and `gate.meta.jsonl`: the log-probability gate of Granite 4.1 3B.
- `THIRD_PARTY_NOTICES.md` covers the SNIPS requests.

## 2026-11-26: results of the replication

- The protocol, the manifest, the code and the gate files were committed as `a1520e1` before the development calls,
  and the development replies with the thresholds as `a7d8d27` before the test and format calls.
- `results/replication/test.jsonl`, `format.jsonl`, their header files and `analysis.json` were added in `c4159ce`:
  12,000 test and 1,200 format calls, each with one stored reply from the first attempt. The primary contrast
  replicated in four of four cells.
- Version 1.1.0.

## 2026-12-19: sampling check

- `SAMPLING_CHECK_PROTOCOL.md` and `sampling_check.py`: ten samples at temperature 1.0, with and without truncation
  of the sampling distribution, for the 500 MASSIVE test requests of the replication and both primary models, and
  six more samples at temperature 0.7 for 250 of them. The hashes of the protocol, the code and the stored replication
  files it reads were recorded in `results/sampling_check/freeze.sha256` before the first call; the protocol, the code
  and the hash file were committed after the run (`6095e6b`).
- `results/sampling_check/samples.jsonl` (23,000 replies, all accepted at the first attempt), its header file and
  `analysis.json` were added in `9f6de20`. Verdict under the protocol: partly holds (L-field ahead in three of four
  primary cells, one unresolved).

## 2026-12-20: controls in the replication cells

- `REPLICATION_ADDENDUM.md` defines an exploratory comparison of the field score with the scores that need no token
  probabilities, their out-of-fold combination and the rules-first ranking in the four replication cells. It was
  written before the analysis was computed and committed separately (`54e09c0`).
- `replication_controls.py` writes `results/replication/controls.json` from the stored test replies (`8cf21fd`).
- Version 1.2.0.
