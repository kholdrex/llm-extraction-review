# Sampling check: is disagreement weak only because of the sampling settings?

Written 19 December 2026, before any call of this check. The SHA-256 of this file, of `src/xreview/sampling_check.py`,
of every module it reuses, of the replication manifest, the committed thresholds and the replication test ledger with
its metadata (the module list is the replication's frozen code list plus this check's module) are written to `results/sampling_check/freeze.sha256` before the first call (`python -m
xreview.sampling_check freeze`, which refuses to overwrite a freeze or to run after collection started). The runner and
the analysis refuse to start if any listed file changed. This is an additional check, not part of the replication of
REPLICATION_PROTOCOL.md; the replication's files, ledgers and analysis are not changed.

## 1. Question

In the replication, disagreement D used four samples at temperature 0.7, with every other sampler setting inherited
from Ollama 0.34.3 (the model files of both primary models set no parameters). D was 0 for 425–589 of the 500–700
requests of a cell, and the advantage of the field score came almost entirely from wrong–correct pairs tied at zero.
Reviewers can object that D was weak by construction. This check asks whether the field score still ranks wrong
records better than disagreement from ten samples at temperature 1.0, with the server's default truncation and with
truncation switched off, and separates the number of samples from the temperature with ten samples at 0.7 on a subset.

## 2. Data, models, environment

- Requests: the 500 MASSIVE test requests of the replication (`massive_test` in `data/replication_manifest.json`),
  labelled prompt, same retrieval and examples (`replication.messages`).
- Models: `qwen2.5:7b-instruct` and `ibm/granite4.1:3b`, with the digests of REPLICATION_PROTOCOL.md Section 3,
  checked against the server before the run; Ollama 0.34.3; same machine (Apple M1 Pro, 16 GB).
- Greedy replies, the field score and correctness are taken unchanged from the replication test ledger (call 0),
  selected with the replication's admission rules and committed thresholds hash; the run and the analysis refuse to
  start unless all 5,000 stored calls of the two cells are admitted. No greedy call is repeated.

## 3. New calls

`num_predict` 256 and `num_ctx` 4096 as before, no log-probabilities. Options not listed are not sent, so they keep
the server defaults, as in the replication.

| Arm | Requests | Temperature | Options sent besides temperature and seed | Seeds | Calls |
|---|---|---|---|---|---|
| `default` | all 500 | 1.0 | none | 101–110 | 10,000 |
| `untruncated` | all 500 | 1.0 | `top_k` 0, `top_p` 1.0, `min_p` 0.0 | 101–110 | 10,000 |
| `t07` | subset of 250 | 0.7 | none | 5–10 | 3,000 |

`top_k` 0 switches top-k off in Ollama's samplers; `top_p` 1.0 and `min_p` 0.0 switch off nucleus and min-p
truncation. Repetition penalty and every other option are left at the server default in all arms, so the two
temperature-1.0 arms differ only in truncation and share seeds. The unanimity of each arm is reported as a check that
the options changed the sampling. The `t07` subset is 250 of the 500 requests drawn with `random.Random(2029).sample`
in manifest order, the same for both models; its six new samples are added to the four stored replication samples
(seeds 1–4) to give ten samples at 0.7.

Order: arms as in the table; within an arm Qwen2.5-7B, then Granite 4.1 3B; requests in manifest order; seeds in order.
One row per attempt in `results/sampling_check/samples.jsonl` with the options sent; a failed call is retried up to
three attempts; an exhausted call stops the run with a non-zero exit. Reruns resume and never resend a call with an
`ok` row. The analysis admits a row only if its invocation header carries this freeze and the pinned versions and its
options are exactly those of its arm and seed; two successes for one call, a success after three failures, a missing
call or an incomplete last line stop the analysis.

## 4. Scores (records compared as intent and slot multiset, `detectors.record_key`; a malformed sample never matches)

- L-field: the replication's `field worst` of the stored greedy reply.
- D_k: share of the first k samples of an arm whose record differs from the greedy record. D_10 uses all ten.
- Secondary sample scores, from the ten samples of an arm: FS, the share of (greedy field, sample) pairs in which the
  sample lacks the field (fields: the intent and each slot pair); WF, the largest share of samples lacking one greedy
  field; JD, the mean multiset Jaccard distance between the greedy record and each sample (`controls.jaccard_distance`).
  FS and WF are 1 for a malformed greedy reply. All are computed exactly as fractions.

## 5. Analysis and decision rule

Outcome: the greedy record is wrong (replication criterion), unchanged.

**Primary cells:** 2 models × arms `default` and `untruncated`. Per cell AUROC(L-field) − AUROC(D_10) with the
replication's paired bootstrap (2,000 resamples of requests, seed 2026, percentile 95% interval, pointwise and
conditional on the seeds). A cell is *L-field better* when the lower bound is above 0, *D better* when the upper bound
is below 0, *unresolved* otherwise, *incomplete* when not estimable.

**Verdict:** *incomplete* if any primary cell is incomplete; otherwise *does not hold* if any cell is *D better* or at
most one is *L-field better*; *holds* if all four are *L-field better*; *partly holds* otherwise. A robustness claim
in the paper needs *holds*.

**Secondary (reported, no decision):** the same contrast in the `t07` cells (250 requests); AUROC of D_k for k = 1…10
per cell; distinct D_10 values, unanimous requests and unanimous wrong records per cell; AUROC(D_10) − AUROC(original
D_4) per cell and AUROC(D_10 untruncated) − AUROC(D_10 default) per model, paired bootstrap; the AUROC difference split
into wrong–correct pairs both at D = 0 and all other pairs, for D_10 and for the original D_4; AUROC of FS, WF and JD
and L-field minus each, paired bootstrap; expected wrong records among the top 30% (150 of 500, 75 of 250) for
L-field, D_10, FS, WF and JD, ties at the cut-off averaged over their order, and the L-field − D_10 difference per
1,000 requests with a paired bootstrap that recomputes the cut-off in every draw; malformed samples among the ten
samples of a cell; samples stopped at the token limit and total sampling seconds of the new calls of a cell (for `t07`,
the six new calls only).

## 6. What this check cannot show

One data set (MASSIVE, English), two models, one machine, one quantisation; ten samples, not more; two temperatures;
seeds fixed. Results are reported in the paper as an additional check dated 19 December 2026, after the replication,
run by the first author with the same code base.
