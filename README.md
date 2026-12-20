# Error signals for language-model information extraction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23112378.svg)](https://doi.org/10.5281/zenodo.23112378)

Code, prompts and model replies for the paper *Detecting errors in intent-and-slot extraction by small local language
models with single-pass token scores* (O. Kholodniak, O. Prokhorov; preprint
[arXiv:2612.23581](https://arxiv.org/abs/2612.23581)).

Small local language models turn requests to a voice assistant into JSON records with an intent and typed slots.
Each record gets an error score that needs no reference annotation of the request, and the records with the highest
scores are sent to manual review. The repository holds five stages of the work:

- the October study (version 1.0.0): three models on 1,000 English MASSIVE test requests, analysed by the plan in
  `PROTOCOL.md`;
- an exploratory reanalysis of the stored October replies (`ADDENDUM.md`), which uses the replies, the MASSIVE
  annotations and the training examples and makes no model call;
- a replication (`REPLICATION_PROTOCOL.md`) on the 700 SNIPS test requests and 500 further MASSIVE test requests
  with Qwen2.5-7B and Granite 4.1 3B, and a check of the prompt format that adds Qwen2.5-3B and Gemma 3 4B;
- an exploratory comparison with the scores that need no token probabilities in the replication cells
  (`REPLICATION_ADDENDUM.md`, from the stored replies);
- a check of the sampling setting (`SAMPLING_CHECK_PROTOCOL.md`) on the 500 MASSIVE requests of the replication: ten
  samples per model and request at temperature 1.0 under each of two truncation settings, and six more at 0.7 for
  250 of the requests.

Three kinds of score are compared:

- **R**, rule checks: a correctly structured object between the first `{` and the last `}` of the reply, known
  intent and slot types, slot types seen with the intent in the training data, slot values present in the request,
  no duplicates (`validate.py`);
- **D**, disagreement: share of four sampled records (temperature 0.7) that differ from the greedy record;
- **L**, token probabilities of the greedy reply: negative log-probability of the whole reply (`L_seq`) and the
  negative of the lowest log-probability among the tokens of the intent, slot types and slot values (`L_field`)
  (`detectors.py`); further token sets and aggregations are in `tokens.py`.

Outcomes are the AUROC for detecting wrong records, the number of wrong records caught and the error left among
accepted records when 10–30% of the records go to review.

## Data and models

- [MASSIVE 1.1](https://github.com/alexa/massive), locale en-US, CC BY 4.0. The archive is downloaded and checked by
  SHA-256 on first use. `data/sample.json` holds the October draw (seed 2026): 1,000 test requests and 100
  development requests, the first 40 of which form the pilot. `data/replication_manifest.json` holds the draws of
  the replication: 500 further test requests, 100 development requests and the 200 requests of the format check.
- SNIPS, the seven-intent benchmark of Snips (CC0 1.0), in the tagged split of
  [Goo et al.](https://github.com/MiuLab/SlotGated-SLU): nine files are downloaded at a pinned commit and checked by
  SHA-256 on first use. The replication uses all 700 test requests and 100 validation requests.
- `qwen2.5:3b-instruct` (digest 357c53fb659c), `gemma3:4b` (a2af6cc3eb7f), `qwen2.5:7b-instruct` (845dbda0ea48) and
  `ibm/granite4.1:3b` (6fd349357287) in Ollama 0.34.3, Q4_K_M, on an Apple M1 Pro with 16 GB; context 4,096 tokens,
  at most 256 output tokens.
- Prompt: a system message with the ontology and one worked example per scenario, plus the eight most similar
  training requests (TF-IDF) in the user message. For MASSIVE the system message is `data/system_prompt.txt`
  without its final line break. The format check also runs the prompt without the `JSON:` label of the worked
  examples.

## Layout

```
src/xreview/              October pipeline (data, validation, prompts, Ollama client, runner, scores, statistics,
                          analysis), reanalysis (tokens.py, controls.py, reanalysis.py) and replication (snips.py,
                          replication.py, replication_analysis.py, replication_controls.py) and the sampling check
                          (sampling_check.py)
scripts/                  draw_scheme.py draws the original pipeline diagram; replication_smoke.py is the check of the replication runner
                          on training requests that was run before the protocol was fixed (it needs the models)
data/                     system_prompt.txt, sample.json, replication_manifest.json
results/                  raw_test.jsonl: October replies, one greedy reply with token log-probabilities and four
                          sampled replies per request; summary.json: October analysis; reanalysis.json: exploratory
                          reanalysis; pilot_*_dev.jsonl: 40 development requests, Qwen2.5-3B, with fixed and with
                          retrieved examples
results/replication/      gate, development, test and format replies, one row per call, each file with its header
                          file; thresholds.json; analysis.json; controls.json (REPLICATION_ADDENDUM.md)
results/sampling_check/   samples.jsonl: 23,000 sampled replies of the sampling check, with its header file;
                          freeze.sha256: hashes recorded before the first call; analysis.json
figures/                  PNG versions of the four plots and diagrams corresponding to the paper's figures
                          (pipeline, samples, token_sets, errors_caught) and two further October plots
                          (risk_coverage, field_probability)
tests/                    unit and integration tests
PROTOCOL.md               October analysis plan; protocol_freeze.sha256 holds the hashes recorded with it
ADDENDUM.md               exploratory analyses defined after the October results were known (2026-11-24)
REPLICATION_PROTOCOL.md   plan of the replication, fixed before its development, test and format calls
REPLICATION_ADDENDUM.md   exploratory controls in the replication cells, written before they were computed (2026-12-20)
SAMPLING_CHECK_PROTOCOL.md  plan of the sampling check, recorded by hashes before its calls (2026-12-19)
CHANGELOG.md              changes after the October plan was fixed
```

## Reproducing the analyses

The October analyses, exploratory reanalysis, replication analyses, controls analysis and sampling-check analysis
run from the stored replies without a model server. Use a Git checkout on macOS or Linux with
Python 3.10+ (checked with 3.11) and [uv](https://docs.astral.sh/uv/): the replication analysis reads the committed development replies
and thresholds through Git, and the replication runner uses file locks that Windows does not provide. The first run
downloads the MASSIVE archive and the nine SNIPS files.

```bash
git clone --branch v1.2.0 https://github.com/kholdrex/llm-extraction-review.git
cd llm-extraction-review
uv sync --locked --extra dev
uv run xreview analyze             # results/summary.json and figures/ from the October replies, about 12 min
uv run xreview reanalyze           # results/reanalysis.json and two more figures (ADDENDUM.md)
uv run python scripts/draw_scheme.py   # figures/pipeline.png
uv run python -m xreview.replication_analysis gate
out=$(mktemp) &&
uv run python -m xreview.replication_analysis analyze --out "$out" &&
cmp "$out" results/replication/analysis.json &&
uv run python -m xreview.replication_controls --out "$out" &&
cmp "$out" results/replication/controls.json &&
uv run python -m xreview.sampling_check analyze &&   # rewrites results/sampling_check/analysis.json
git diff --exit-code results/sampling_check/analysis.json &&
uv run pytest
```

Notes for reading the files:

- Development, test and format rows identify their call by phase, data set, prompt arm, model, request id and call
  index; call 0 is the greedy call with token log-probabilities, calls 1–4 are the samples. The gate file, written
  earlier, holds 20 greedy calls of Granite 4.1 3B and has no phase field. Prompts, seeds and temperatures are
  rebuilt by the code and are not stored in the rows. For Qwen2.5-7B and Granite 4.1 3B the labelled replies of
  the format check are their greedy test replies, so `format.jsonl` holds 1,200 calls for four models and two
  prompts on 200 requests.
- In `results/reanalysis.json` the key `nearest similarity` holds one minus the largest cosine similarity of the
  request to a training request.
- Six of the source files listed in `protocol_freeze.sha256` have changed since October (see `CHANGELOG.md`), and
  the last line of that file is a timestamp, which `shasum -c` reports as malformed. The released code reproduces
  `results/summary.json` from the stored replies.

## Re-running the models

The October run needs Ollama with the three October models pulled. `uv run xreview run test --out runs/test.jsonl`
writes a new run to its own file and resumes it after a complete line (resuming assumes unchanged prompts, models
and settings); a last line cut off by an interruption has to be removed by hand before resuming. Without `--out`
the command resumes `results/raw_test.jsonl`, which is already complete. A new run is analysed with
`uv run xreview analyze --raw runs/test.jsonl --figures runs/figures`.

A new run of the replication starts from a separate checkout of commit `a1520e1` and follows Section 5.1 of
`REPLICATION_PROTOCOL.md`, with `uv run python` in place of `python`. The runner skips calls that have an `ok` reply
and allows up to three failed attempts per call; this checkout already holds an `ok` reply for every call.

Sampling in Ollama is seeded, but outputs can differ between Ollama versions and hardware.

## License

Code: MIT. `data/system_prompt.txt` contains annotated English requests from MASSIVE 1.1, the manifests identify
benchmark requests, and the stored model replies can repeat their wording. MASSIVE, including its English part
derived from SLURP, is licensed under CC BY 4.0; the SNIPS benchmark was released under CC0 1.0. See
`THIRD_PARTY_NOTICES.md`.
