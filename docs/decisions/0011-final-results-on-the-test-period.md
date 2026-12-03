# 0011 — Final results on the test period

**Status:** Plan written by Person A on 2026-12-03 and committed before the test period was
opened. The results are added below it after the one run, and the plan above them is not
edited. Results added 2026-12-03, from the one run at commit `2103dfc`.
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

## Results (added after the run)

**The run:** commit `2103dfc` (the plan above and the code switch), no uncommitted changes,
2026-12-03 17:00 UTC. It succeeded the first time: nothing was fixed or repeated.

- **Trained on** 2,505,728 events, 2015-05-03 to 2015-09-03. After filtering, the grid is
  213,697 users × 56,297 products, 773,962 filled cells.
- **Scored on** 249,913 events, 2015-09-04 to 2015-09-18.

### The main number

Product page exam, any interaction, 23,570 scored users. 95% ranges in brackets.

| Model | Recall@10 | NDCG@10 | Coverage | Fallback |
| --- | --- | --- | --- | --- |
| ALS | **0.2325** (0.2275–0.2375) | **0.1503** (0.1465–0.1537) | 63.8% | 22.3% |
| item-to-item | 0.2142 (0.2094–0.2190) | 0.1441 (0.1405–0.1474) | 74.4% | 22.3% |
| BPR | 0.1743 (0.1698–0.1789) | 0.1152 (0.1120–0.1183) | 64.0% | 22.3% |
| recently popular | 0.0099 (0.0088–0.0109) | 0.0061 (0.0054–0.0069) | 0.02% | |
| most-popular | 0.0062 (0.0052–0.0072) | 0.0031 (0.0026–0.0036) | 0.02% | |
| random | 0.0003 (0.0001–0.0005) | 0.0002 (0.0001–0.0003) | 93.6% | |

"Fallback" is the share of users whose product the model had never seen, so recently popular
answered for it, as on the live site.

**The paired comparison**, ALS minus item-to-item, on the same 23,570 users:

| Metric | Difference |
| --- | --- |
| Recall@10 | +0.0184 (+0.0151 to +0.0217) |
| NDCG@10 | +0.0062 (+0.0042 to +0.0082) |

### Against the plan

1. **The three models beat all three baselines: yes**, by far. Item-to-item finds about 22
   times as many of the products users went on to touch as recently popular, the best
   baseline; ALS about 23 times.
2. **BPR is third: yes.** It is below item-to-item and ALS on both metrics, with ranges that
   do not overlap.
3. **ALS against item-to-item: ALS's lead is confirmed.** Both paired ranges lie entirely
   above 0, the rule set in the plan. ALS finds 8.5% more (0.2325 against 0.2142). It is
   ahead on Recall@10 by the 0004 rule too: the two ranges do not overlap. On NDCG@10, the two
   ranges side by side overlap slightly (0.1465–0.1474). The paired comparison was chosen
   before the run as the decider for this pair, because it removes the differences between
   users that both models face.
4. **The scores are almost the same as on validation**: ALS 0.2346 → 0.2325, item-to-item
   0.2154 → 0.2142, BPR 0.1786 → 0.1743 (Recall@10). This was not predicted. Two effects meet
   here and cannot be separated: two more weeks of training data, and the loss of the tuning
   optimism. The validation-period levels hold up on data nobody tuned on, but how much each
   effect contributed is unknown.

Recently popular again beats most-popular (0.0099 against 0.0062, ranges apart), as in 0005.

### The other rows

Reported in full, as planned. They decide nothing.

| Model | Exam | Hits | Users | Recall@10 | NDCG@10 |
| --- | --- | --- | --- | --- | --- |
| ALS | product page | cart or purchase | 1,325 | 0.1922 (0.1728–0.2113) | 0.1189 (0.1049–0.1330) |
| item-to-item | product page | cart or purchase | 1,325 | 0.1852 (0.1647–0.2050) | 0.1258 (0.1111–0.1404) |
| BPR | product page | cart or purchase | 1,325 | 0.1522 (0.1353–0.1702) | 0.0892 (0.0769–0.1006) |
| recently popular | product page | cart or purchase | 1,325 | 0.0144 (0.0086–0.0204) | 0.0074 (0.0043–0.0106) |
| most-popular | product page | cart or purchase | 1,325 | 0.0068 (0.0031–0.0110) | 0.0032 (0.0015–0.0052) |
| random | product page | cart or purchase | 1,325 | 0.0000 (0.0000–0.0000) | 0.0000 (0.0000–0.0000) |
| ALS | personal | any | 3,742 | 0.0673 (0.0606–0.0749) | 0.0417 (0.0373–0.0467) |
| item-to-item | personal | any | 3,742 | 0.0561 (0.0503–0.0629) | 0.0370 (0.0327–0.0417) |
| BPR | personal | any | 3,742 | 0.0367 (0.0315–0.0423) | 0.0231 (0.0197–0.0269) |
| recently popular | personal | any | 3,742 | 0.0080 (0.0058–0.0106) | 0.0050 (0.0038–0.0063) |
| most-popular | personal | any | 3,742 | 0.0041 (0.0024–0.0060) | 0.0022 (0.0014–0.0029) |
| random | personal | any | 3,742 | 0.0005 (0.0000–0.0013) | 0.0003 (0.0000–0.0006) |
| ALS | personal | cart or purchase | 222 | 0.0781 (0.0465–0.1141) | 0.0464 (0.0271–0.0688) |
| item-to-item | personal | cart or purchase | 222 | 0.0765 (0.0459–0.1082) | 0.0483 (0.0271–0.0701) |
| BPR | personal | cart or purchase | 222 | 0.0458 (0.0233–0.0728) | 0.0329 (0.0174–0.0521) |
| recently popular | personal | cart or purchase | 222 | 0.0210 (0.0069–0.0381) | 0.0126 (0.0054–0.0212) |
| most-popular | personal | cart or purchase | 222 | 0.0093 (0.0019–0.0207) | 0.0054 (0.0015–0.0108) |
| random | personal | cart or purchase | 222 | 0.0000 (0.0000–0.0000) | 0.0000 (0.0000–0.0000) |

- **Cart or purchase, product page: ALS and item-to-item cannot be told apart.** Paired, ALS
  minus item-to-item: Recall@10 +0.0071 (−0.0085 to +0.0206), NDCG@10 −0.0069 (−0.0164 to
  +0.0023). Both ranges include 0. Only 1,325 users bought or carted, the same limit as on
  validation (0008).
- **The personal exam** keeps the order ALS, item-to-item, BPR. ALS and item-to-item overlap,
  as on validation.
- **The smallest row (222 users):** BPR's range overlaps recently popular's, so there BPR
  cannot be shown to beat the best baseline. ALS and item-to-item can.

## Consequences

- **These are the thesis's final accuracy numbers.** The validation tables in 0004–0008 stay
  as the record of how the settings were chosen, not as results.
- **ALS is the most accurate model on Retailrocket's product pages, by a small, measurable
  margin**, confirmed on data it was not tuned on. Item-to-item is close behind and far
  cheaper (0008: about a second to train against about 20, a file a sixth the size), so the
  case for offering both, and letting the gate choose per store (0009), stands.
- **The test period is now used up.** Scoring it again after any change would be after the
  fact, and has to be reported as such.
- Nothing in the code or the deployed system changes because of the result.

## Limits

- **One shop, one fortnight.** Retailrocket is a single anonymised store; another shop or
  season may rank the models differently, which is what the per-store gate is for.
- **It measures prediction, not persuasion** (0006): a hit is a product the user touched
  anyway, without being shown the list. Whether showing it changes what people buy needs a
  live test, beyond this thesis.
- **The test period was not completely unseen.** Its size and its overlap with the training
  data were counted in 0003, before any model existed. No score was computed on it.
- **The cart-or-purchase and personal rows are small** (222 to 3,742 users). They show the
  direction, not a ranking.
