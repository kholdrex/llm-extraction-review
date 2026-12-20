# Addendum to the replication: controls without token probabilities

Written on 2026-12-20, after the replication had been analysed (`results/replication/analysis.json`) and before any
of the analyses below was computed. It does not change `REPLICATION_PROTOCOL.md` or its analysis. The analyses use
only the stored test replies of the four replication cells; no model is called. They are exploratory.

## Question

In the first study, two scores that need no token probabilities came close to the field score: the share of
retrieved examples whose slot types differ from the predicted record (AUROC 0.752–0.800) and a fitted combination of
all such scores (`ADDENDUM.md`). Does the advantage of the field score over these controls hold in the four
replication cells, and what does placing the records flagged by the rule checks first add?

## Scores

Per cell (SNIPS and MASSIVE × Qwen2.5-7B and Granite 4.1 3B), on the greedy test reply of each request, with the
data set's ontology and the retriever that built the prompts (`replication.build`, eight neighbours from the
training split):

- `L-field`, `R`, `D` as in the replication analysis;
- the controls of `ADDENDUM.md`: output tokens (returned token/log-probability pairs), predicted slots (0 for a reply
  that is not well-formed), request words, nearest similarity (1 minus the largest TF-IDF cosine similarity to a
  training request), retrieved intents and retrieved slot types (share of the eight retrieved examples whose intent,
  or multiset of slot types, differs from the record; 1 for a reply that is not well-formed);
- `R+L`: the records flagged by `R` first, then by `L-field` (`analysis.rules_first`);
- `no probabilities`: the out-of-fold logistic combination of R and the six controls, fitted as in `ADDENDUM.md`
  (`stats.out_of_fold`, five folds, seed 2026).

## Analyses

All intervals use the replication's paired bootstrap (2,000 resamples of requests, seed 2026, percentile 95%).

1. AUROC with interval of every score above.
2. Paired AUROC differences: `L-field` − retrieved slot types; `L-field` − nearest similarity; `L-field` −
   no probabilities; `R+L` − `L-field`.
3. Wrong records caught per 1,000 requests at budgets of 10, 20 and 30% by `L-field` minus retrieved slot types and
   by `L-field` minus no probabilities, with the replication's fixed tie order (`analysis.ties`).

No decision rule; the intervals are pointwise. `python -m xreview.replication_controls --out
results/replication/controls.json` writes the result.
