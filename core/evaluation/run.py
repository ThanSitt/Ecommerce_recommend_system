"""Score models on a held-out period and print the results table.

    python -m core.evaluation.run --model popular
    python -m core.evaluation.run --model random popular
    python -m core.evaluation.run --model popular --dataset fixture
    python -m core.evaluation.run --compare als item-to-item

Each model is trained on the training grid, asked for 10 recommendations per scored
user, and marked against the answer key. Scores are averages over the scored users.

Every model sits two exams. The product page exam tests `similar_items`, what the live
endpoint serves, across the whole site, so it is the main number for the deployed system.
The personal exam tests `recommend_for_user`. Their scores cover different users, so they
cannot be compared with each other; compare models within one exam. See docs/decisions/0004,
0005 and 0006.

`--compare A B` adds the paired difference A minus B on the product page exam: the 95%
range of the per-user differences, as in the deployment gate (docs/decisions/0009).

The validation period is the default and the only one to tune on. `--period test` scores
the sealed test period, once, for the final results (docs/decisions/0011): the models are
then trained on everything before it, the validation period included. Nothing may be tuned
after that run.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from core.evaluation.answer_key import (
    ANY_INTERACTION,
    CART_OR_PURCHASE,
    AnswerKey,
    ProductPageKey,
    build_answer_key,
    build_product_page_key,
)
from core.evaluation.metrics import (
    bootstrap_range,
    catalogue_coverage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from core.models.base import ColdStartError, Recommender
from core.training.train import MODELS, fit_fallback, prepare

HITS = {"any": ANY_INTERACTION, "cart or purchase": CART_OR_PURCHASE}
PERSONAL = "personal"
PRODUCT_PAGE = "product page"
VALIDATION = "validation"
TEST = "test"
METRICS = {"recall": "Recall@10", "ndcg": "NDCG@10", "precision": "Precision@10"}


@dataclass
class Results:
    """One row of the results table. Each `*_range` is the 95% bootstrap range."""

    model: str
    exam: str
    hits: str
    users: int
    precision: float
    precision_range: tuple[float, float]
    recall: float
    recall_range: tuple[float, float]
    ndcg: float
    ndcg_range: tuple[float, float]
    coverage: float
    # Share of scored users whose list came from the fallback, not the model. Part of the
    # score, as on the live site, so it has to be visible.
    fallback_share: float = 0.0
    # The users scored, and each one's score per metric in that order, for pairing two
    # models' results (paired_difference).
    scored: list[str] = field(default_factory=list, repr=False)
    scores: dict[str, list[float]] = field(default_factory=dict, repr=False)


@dataclass
class Difference:
    """`first` minus `second`, user by user, on one exam and one kind of hit."""

    first: str
    second: str
    exam: str
    hits: str
    metric: str
    difference: float
    difference_range: tuple[float, float]


def paired_difference(first: Results, second: Results, metric: str) -> Difference:
    """The paired comparison: the average and 95% range of the per-user differences.

    Both models face the same users, so this range is tighter than the two models' own
    ranges side by side. A range that does not include 0 is a measurable difference.
    """
    if (first.exam, first.hits) != (second.exam, second.hits) or first.scored != second.scored:
        raise ValueError("only results from the same exam, hits and users can be paired")
    difference = [a - b for a, b in zip(first.scores[metric], second.scores[metric], strict=True)]
    return Difference(
        first=first.model,
        second=second.model,
        exam=first.exam,
        hits=first.hits,
        metric=metric,
        difference=_mean(difference),
        difference_range=bootstrap_range(difference),
    )


def evaluate(
    model: Recommender,
    key: AnswerKey,
    hits: str,
    k: int = 10,
    fallback: Recommender | None = None,
) -> Results:
    """The personal exam: score `recommend_for_user` against an answer key.

    When the model has nothing to recommend to a user, the fallback answers, as in the
    product page exam. Without a fallback, the ColdStartError is raised.
    """
    if not key.relevant:
        raise ValueError("the answer key has no users to score")
    lists: dict[str, list[str]] = {}
    gave_up = 0
    for user in key.relevant:
        try:
            answer = model.recommend_for_user(user, n=k)
        except ColdStartError:
            if fallback is None:
                raise
            answer = fallback.recommend_for_user(user, n=k)
            gave_up += 1
        lists[user] = [item for item, _ in answer]
    results = _mark(model, PERSONAL, hits, lists, key.relevant, k)
    results.fallback_share = gave_up / len(lists)
    return results


def evaluate_product_page(
    model: Recommender,
    fallback: Recommender,
    key: ProductPageKey,
    hits: str,
    k: int = 10,
) -> Results:
    """The product page exam: score `similar_items` the way the endpoint serves it.

    When the model has no basis to answer, the fallback answers, exactly as on the live
    site, so what is measured is what is served.
    """
    if not key.relevant:
        raise ValueError("the answer key has no users to score")
    lists, gave_up = product_page_lists(model, fallback, key, k)
    results = _mark(model, PRODUCT_PAGE, hits, lists, key.relevant, k)
    results.fallback_share = sum(key.questions[u] in gave_up for u in lists) / len(lists)
    return results


def product_page_lists(
    model: Recommender, fallback: Recommender, key: ProductPageKey, k: int = 10
) -> tuple[dict[str, list[str]], set[str]]:
    """What each scored user is shown on their product page: the model's list, or the
    fallback's where the model has no basis to answer. Also returns the pages the fallback
    answered."""
    # The answer depends only on the product, and many users share a first product.
    pages: dict[str, list[str]] = {}
    gave_up: set[str] = set()
    for item in set(key.questions.values()):
        try:
            answer = model.similar_items(item, n=k)
        except ColdStartError:
            answer = fallback.similar_items(item, n=k)
            gave_up.add(item)
        pages[item] = [recommended for recommended, _ in answer]
    return {user: pages[key.questions[user]] for user in key.relevant}, gave_up


def _mark(
    model: Recommender,
    exam: str,
    hits: str,
    lists: dict[str, list[str]],
    relevant: dict[str, frozenset[str]],
    k: int,
) -> Results:
    """Mark each user's list against their answers and average over the users."""
    scores = {
        metric: [score(lists[u], relevant[u], k) for u in lists]
        for metric, score in [
            ("precision", precision_at_k), ("recall", recall_at_k), ("ndcg", ndcg_at_k),
        ]
    }
    return Results(
        model=model.name,
        exam=exam,
        hits=hits,
        users=len(lists),
        precision=_mean(scores["precision"]),
        precision_range=bootstrap_range(scores["precision"]),
        recall=_mean(scores["recall"]),
        recall_range=bootstrap_range(scores["recall"]),
        ndcg=_mean(scores["ndcg"]),
        ndcg_range=bootstrap_range(scores["ndcg"]),
        coverage=catalogue_coverage(lists.values(), model.metadata.n_items),
        scored=list(lists),
        scores=scores,
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def run(dataset: str, models: list[str], period: str = VALIDATION) -> list[Results]:
    """Train each model and score it on `period`: VALIDATION, or TEST for the final run."""
    if period not in (VALIDATION, TEST):
        raise ValueError(f"unknown period {period!r}; choose {VALIDATION!r} or {TEST!r}")
    final = period == TEST
    prepared = prepare(dataset, final=final)
    grid = prepared.grid
    future = prepared.test if final else prepared.validation
    page_keys = _with_users(PRODUCT_PAGE, {
        hits: build_product_page_key(prepared.train_all, future, types)
        for hits, types in HITS.items()
    })
    personal_keys = _with_users(PERSONAL, {
        hits: build_answer_key(grid, future, types) for hits, types in HITS.items()
    })
    fallback = fit_fallback(dataset, grid)

    results = []
    for name in models:
        model = MODELS[name](store_id=dataset)
        model.fit(grid)
        for hits, key in page_keys.items():
            results.append(evaluate_product_page(model, fallback, key, hits))
        for hits, key in personal_keys.items():
            results.append(evaluate(model, key, hits, fallback=fallback))
    return results


def _with_users(exam: str, keys: dict) -> dict:
    """Drop keys with nobody to score, which happens on small samples, with a note."""
    for hits, key in keys.items():
        if not key.relevant:
            print(f"skipping {exam} exam, hits={hits!r}: no users to score")
    return {hits: key for hits, key in keys.items() if key.relevant}


def format_table(results: list[Results]) -> str:
    """Headline metrics first; each score with its 95% range in brackets."""
    lines = [
        "| model | exam | hits | users | Recall@10 | NDCG@10 | Precision@10 | coverage | fallback |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(
            f"| {r.model} | {r.exam} | {r.hits} | {r.users:,} "
            f"| {_with_range(r.recall, r.recall_range)} "
            f"| {_with_range(r.ndcg, r.ndcg_range)} "
            f"| {_with_range(r.precision, r.precision_range)} "
            f"| {r.coverage:.4f} | {r.fallback_share:.4f} |"
        )
    return "\n".join(lines)


def _with_range(value: float, bounds: tuple[float, float]) -> str:
    return f"{value:.4f} ({bounds[0]:.4f}-{bounds[1]:.4f})"


def compare(results: list[Results], first: str, second: str) -> list[Difference]:
    """`first` minus `second` on every product page row, for Recall@10 and NDCG@10."""
    rows = {(r.model, r.hits): r for r in results if r.exam == PRODUCT_PAGE}
    return [
        paired_difference(rows[first, hits], rows[second, hits], metric)
        for hits in HITS
        if (first, hits) in rows and (second, hits) in rows
        for metric in ("recall", "ndcg")
    ]


def format_differences(differences: list[Difference]) -> str:
    lines = [
        "| comparison | exam | hits | metric | difference |",
        "| --- | --- | --- | --- | --- |",
    ]
    for d in differences:
        lines.append(
            f"| {d.first} minus {d.second} | {d.exam} | {d.hits} | {METRICS[d.metric]} "
            f"| {d.difference:+.4f} ({d.difference_range[0]:+.4f} to "
            f"{d.difference_range[1]:+.4f}) |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", nargs="+", choices=sorted(MODELS), default=sorted(MODELS))
    parser.add_argument("--dataset", choices=["fixture", "retailrocket"], default="retailrocket")
    parser.add_argument(
        "--period", choices=[VALIDATION, TEST], default=VALIDATION,
        help="test: the final, one-time scoring of the sealed test period (Phase 6)",
    )
    parser.add_argument(
        "--compare", nargs=2, choices=sorted(MODELS), metavar="MODEL",
        help="also print the paired difference: first model minus second",
    )
    args = parser.parse_args(argv)
    models = list(args.model)
    for name in args.compare or []:
        if name not in models:
            models.append(name)
    print(f"period: {args.period}")
    results = run(args.dataset, models, args.period)
    print(format_table(results))
    if args.compare:
        print()
        print(format_differences(compare(results, *args.compare)))


if __name__ == "__main__":
    main()
