# 0011 — Final results on the test period

**Status:** Plan written by Person A on 2026-12-03 and committed before the test period was
opened. The results are added below it after the one run, and the plan above them is not
edited.
**Decided by:** Person A
**Affects:** every final number in the thesis; `core/data/prepare.py` and
`core/evaluation/run.py` (the test period's code path)

## Context

Every number so far (0004–0008) comes from the validation period, 2015-08-21 to 2015-09-04,
and every setting was chosen on it: about 25 settings for item-to-item, 18 for ALS, 9 for
BPR. A score on the period you chose settings on is optimistic, because some of the chosen
settings fit that period's quirks. 0008 notes that ALS's lead over item-to-item (Recall@10
+0.019) is small enough to be partly that.

The test period, from 2015-09-04 to the end of the file (2015-09-18), was set aside for this
in 0003. No model has been scored on it. Its size and its overlap with the training period
were counted once, in 0003 (Consequences), before any model existed.

The test period is opened once. After that, nothing may be tuned: a setting changed after
seeing test scores makes the test a second validation period, and the final numbers
optimistic again.

## Plan (written before the run)

### What is trained

- **Training data:** every event before 2015-09-04, the training and validation periods
  together. The settings are already chosen, and a shop would retrain on its latest events
  (0009 retrains weekly), so a model trained a fortnight before the test period would be
  unrealistically out of date.
- **Same preparation as before:** 2 products per user and 3 users per product, applied to the
  training data only; event weights view 1, cart 3, purchase 5 (0003, 0008).
- **Same settings, no changes:**

  | Model | Settings |
  | --- | --- |
  | random | none |
  | most-popular | none |
  | recently popular | last 14 days (0005) |
  | item-to-item | BM25, K1 1.2, B 0.75, 50 neighbours (0006) |
  | ALS | 200 factors, regularisation 10, alpha 200, 15 iterations, seed 0 (0008) |
  | BPR | 100 factors, learning rate 0.1, regularisation 0.01, 100 iterations, seed 0, one thread (0008) |

- **Fallback:** recently popular, trained on the same data, answers where a model cannot, as
  on the live site (0005).

### What is scored

- Every model on both exams (product page and personal) and both kinds of hit (any
  interaction, cart or purchase), with the answer keys of 0004 and 0005. The answers come from
  the test period; the product page question is each user's first product in it.
- **The main number:** the product page exam, any interaction, **Recall@10 and NDCG@10**, each
  with its 95% bootstrap range (1,000 draws, seed 0). The other rows are reported in full but
  decide nothing.

### How "better" is decided

- **Between any two models:** better only if their 95% ranges do not overlap (0004), as for
  every validation result.
- **ALS against item-to-item**, the one close call, is decided by the **paired comparison**:
  ALS minus item-to-item, user by user, on the main row, for Recall@10 and for NDCG@10 (the
  method of 0008's checks and of the gate in 0009).
  - range entirely above 0: ALS's lead is confirmed;
  - range includes 0: no measurable difference;
  - range entirely below 0: item-to-item is ahead.

### What we expect

Written down now so that the results can be compared with what was expected:

1. **Item-to-item, ALS and BPR beat all three baselines** on the main number, clearly.
2. **BPR is third**, behind ALS and item-to-item.
3. **ALS against item-to-item is uncertain.** ALS led on validation, but by little, after
   more tuning. The test may confirm the lead, shrink it to nothing, or reverse it.
4. **No prediction of the exact scores.** The models now learn from two more weeks, which
   should help, while losing the tuning optimism should hurt.

### The run

One command, at the commit that adds this plan:

    python -m core.evaluation.run --period test --compare als item-to-item

- Whatever it prints is reported, including results against our expectations.
- If the run fails before printing any scores (a crash, running out of memory), the cause is
  fixed and the run repeated: nothing has been seen yet. Any such fix is recorded here.
- If a bug in the scoring is found after the scores are seen, it is fixed, and both numbers are
  reported, with the reason.
- Anything analysed after the run is marked as **after the fact**, and no setting, filter or
  model is changed because of it.
- Nothing in the deployed system changes because of the result: the gate (0009) already
  decides per store which model is served.
