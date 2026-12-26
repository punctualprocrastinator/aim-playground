"""The scikit-learn half of check C8: a TF-IDF author classifier (``[analysis]`` extra).

`audit.style_leak` validates its input, calls `tfidf_correct` and turns the per-group hits into
a `StyleLeakResult`. Kept here so the core and `audit` never import scikit-learn.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Sequence
from typing import Any

__all__ = ["tfidf_correct"]


def tfidf_correct(
    texts: Sequence[str], authors: Sequence[str], groups: Sequence[Hashable], *, seed: int = 0
) -> dict[Any, list[float]]:
    """Held-out hits (1.0 / 0.0) of a TF-IDF author classifier, by group.

    Character 2-4-gram TF-IDF (``char_wb``, sublinear tf) and a logistic regression, with
    `GroupKFold` over `groups` (up to 5 folds), so a group's texts are never split between
    training and test. A training fold with one author only predicts that author.

    Raises:
        ImportError: scikit-learn is not installed.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    ids = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    folds = GroupKFold(n_splits=min(5, len(ids)))
    hits: dict[Any, list[float]] = defaultdict(list)
    for train, test in folds.split(list(texts), list(authors), [ids[g] for g in groups]):
        train_authors = [authors[i] for i in train]
        if len(set(train_authors)) < 2:
            guess = [train_authors[0]] * len(test)
        else:
            vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
            model = LogisticRegression(max_iter=1000, random_state=seed)
            model.fit(vectorizer.fit_transform([texts[i] for i in train]), train_authors)
            guess = list(model.predict(vectorizer.transform([texts[i] for i in test])))
        for i, g in zip(test, guess, strict=True):
            hits[groups[i]].append(1.0 if g == authors[i] else 0.0)
    return dict(hits)
