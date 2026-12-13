import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

MAX_CHARS = 10000


def crop(text):
    if len(text) <= MAX_CHARS:
        return text
    return text[:5000] + "\n" + text[-5000:]


def style(text):
    chars = max(len(text), 1)
    words = re.findall(r"[^\W\d_]+", text.lower())
    sentences = [len(part.split()) for part in re.split(r"[.!?。！？]+", text) if part.strip()]
    counts = Counter(words)
    return [
        np.log1p(len(text)),
        len(counts) / max(len(words), 1),
        np.mean([len(word) for word in words]) if words else 0,
        np.mean(sentences) if sentences else 0,
        np.std(sentences) if sentences else 0,
        *(text.count(char) / chars for char in "\n,;:!?—-#*|<>«»"),
        sum(char.isupper() for char in text) / chars,
        sum(char.isdigit() for char in text) / chars,
        sum("а" <= char <= "я" or char == "ё" for char in text.lower()) / chars,
        len(re.findall(r"(?m)^\s*(?:[-*#]|\d+\.)\s", text)) / chars,
    ]


def lexical_model():
    return make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=180000,
                        sublinear_tf=True, min_df=3, dtype=np.float32),
        LogisticRegression(C=8, max_iter=500, class_weight="balanced", solver="liblinear"),
    )


def diverse_model():
    return make_pipeline(
        FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=160000,
                                     sublinear_tf=True, min_df=3, dtype=np.float32)),
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=90000, sublinear_tf=True,
                                     min_df=2, dtype=np.float32)),
        ], transformer_weights={"char": 1.0, "word": 0.75}),
        LinearSVC(C=1.5, class_weight="balanced", dual="auto", random_state=42),
    )



def style_model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import FunctionTransformer

    return make_pipeline(
        FunctionTransformer(styles),
        HistGradientBoostingClassifier(max_leaf_nodes=15, max_iter=160, random_state=42),
    )


def styles(texts):
    return np.asarray([style(text) for text in texts])


def combine(lexical, stylistic, diverse):
    return 0.45 * lexical + 0.10 * stylistic + 1.35 * diverse


def score(models, texts):
    lexical, stylistic, diverse = models
    return combine(lexical.decision_function(texts), stylistic.decision_function(texts),
                   diverse.decision_function(texts))
