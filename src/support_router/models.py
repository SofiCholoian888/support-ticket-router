"""Конфигурации моделей, обучение и откалиброванный intent-классификатор."""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, normalize
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .config import SEED
from .taxonomy import INTENTS
from .text import preprocess, preprocess_batch


def make_model(name="lr_word (baseline)", seed=SEED):
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                           lowercase=False, sublinear_tf=True)
    feat = word
    if name.startswith('semantic_'):
        from .semantic_encoder import FrozenSentenceEncoder
        feat = FrozenSentenceEncoder()
    if name == "linsvc_wc_C1":
        feat = FeatureUnion([
            ("w", word),
            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                  max_features=50000, lowercase=False, sublinear_tf=True))])
    elif name == "linsvc_char_C1":
        feat = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                               max_features=50000, lowercase=False, sublinear_tf=True)
    if name.startswith("lr_") or name == "semantic_lr_C1":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed,
                                 solver="lbfgs")
    elif name.startswith("sgd_"):
        alpha = {"sgd_w_a1e-4": 1e-4, "sgd_w_a5e-5": 5e-5, "sgd_w_a2e-5": 2e-5}[name]
        clf = SGDClassifier(loss="modified_huber", alpha=alpha, max_iter=3000,
                            class_weight="balanced", random_state=seed)
    elif name == "nb_word":
        from sklearn.naive_bayes import MultinomialNB
        clf = MultinomialNB(alpha=.1)
    elif name == 'semantic_svc_C1':
        clf = LinearSVC(C=1.,class_weight='balanced',dual='auto',max_iter=10000,random_state=seed)
    else:
        c = {"linsvc_w_C0.5": .5, "linsvc_w_C1": 1., "linsvc_w_C3": 3.,
             "linsvc_char_C1": 1.,
             "linsvc_wc_C1": 1.}[name]
        clf = LinearSVC(C=c, class_weight="balanced", dual="auto", max_iter=10000,
                        random_state=seed)
    return Pipeline([("preprocess", FunctionTransformer(preprocess_batch, validate=False)),
                     ("features", feat), ("clf", clf)])

CONFIG_NAMES = ["lr_word (baseline)", "sgd_w_a1e-4", "sgd_w_a5e-5", "sgd_w_a2e-5",
                "linsvc_w_C0.5", "linsvc_w_C1", "linsvc_w_C3", "linsvc_char_C1", "linsvc_wc_C1",
                "semantic_lr_C1", "semantic_svc_C1"]

def fit_model(name, frame):
    texts, labels = frame.text.tolist(), frame.intent.tolist()
    if set(labels) != set(INTENTS):
        raise ValueError("Intent training must contain all 27 original Bitext labels")
    with threadpool_limits(limits=1):
        return make_model(name).fit(texts, labels)

def checked_proba(model, texts):
    if not hasattr(model, "predict_proba"):
        raise ValueError("MODEL_NO_PROBA")
    classes = np.asarray(model.classes_)
    if set(map(str, classes)) != set(INTENTS) or len(classes) != len(INTENTS):
        raise ValueError("Classifier artifact must expose exactly the 27 original Bitext intents")
    p = np.asarray(model.predict_proba(texts), dtype=float)
    if p.shape != (len(texts), len(classes)) or len(set(classes)) != len(classes):
        raise ValueError("MODEL_BAD_PROBA_SHAPE")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-6):
        raise ValueError("MODEL_INVALID_PROBA")
    return p

@dataclass
class IntentClassifierBundle:
    model: Any
    base_model: Any
    reference_matrix: Any
    model_name: str
    policy: dict = field(default_factory=dict)
    model_id: str = field(default_factory=lambda: "intent-" + uuid.uuid4().hex[:16])
    metadata: dict = field(default_factory=dict)
    reference_texts: Any = None
    reference_intents: Any = None
    novelty_vectorizer: Any = None
    novelty_matrix: Any = None

    @property
    def classes_(self):
        return self.model.classes_

    def predict_proba(self, texts):
        return self.model.predict_proba(list(texts))

    def predict(self, texts):
        p = checked_proba(self, list(texts))
        return np.asarray(self.classes_)[p.argmax(axis=1)]

    def similarity(self, texts):
        texts = list(texts)
        if not texts:
            return np.empty(0, dtype=float)
        if self.novelty_vectorizer is not None and self.novelty_matrix is not None:
            x = normalize(self.novelty_vectorizer.transform(texts),norm='l2',copy=False)
            reference = self.novelty_matrix
        else:
            x = normalize(self.base_model[:-1].transform(texts),norm='l2',copy=True)
            reference = self.reference_matrix
        # Dense or sparse matrices supported; process bounded batches.
        scores = []
        for start in range(0,len(texts),64):
            batch=x[start:start+64]
            product = batch @ reference.T
            if sparse.issparse(product):
                scores.extend(product.max(axis=1).toarray().ravel().tolist())
            else:
                scores.extend(np.asarray(product).max(axis=1).ravel().tolist())
        return np.asarray(scores,dtype=float)

class TemperatureProbabilityModel:
    """Expose softmax probabilities from a frozen multiclass margin model."""

    def __init__(self, base_model, temperature: float):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.base_model = base_model
        self.temperature = float(temperature)
        self.classes_ = np.asarray(base_model.classes_)

    def predict_proba(self, texts):
        scores = np.asarray(self.base_model.decision_function(list(texts)), dtype=float)
        if scores.ndim != 2 or scores.shape[1] != len(self.classes_):
            raise ValueError("Expected one decision score column per intent")
        if not np.isfinite(scores).all():
            raise ValueError("Decision scores must be finite")
        return softmax(scores / self.temperature, axis=1)


def _nll(scores: np.ndarray, indices: np.ndarray, temperature: float) -> float:
    probabilities = softmax(scores / temperature, axis=1)
    chosen = probabilities[np.arange(len(indices)), indices]
    return float(-np.log(np.clip(chosen, 1e-15, 1.0)).mean())


def fit_temperature(scores, labels, classes) -> float:
    """Fit one positive scalar on calibration margins by multiclass log loss."""
    scores = np.asarray(scores, dtype=float)
    classes = list(map(str, classes))
    labels = list(map(str, labels))
    if scores.ndim != 2 or scores.shape != (len(labels), len(classes)):
        raise ValueError("Scores must have shape (n_examples, n_classes)")
    if not len(labels) or not np.isfinite(scores).all():
        raise ValueError("Temperature fitting requires finite non-empty scores")
    index = {label: i for i, label in enumerate(classes)}
    if set(labels) - set(index):
        raise ValueError("Calibration labels must be present in model classes")
    y = np.asarray([index[label] for label in labels], dtype=int)
    result = minimize_scalar(
        lambda log_temperature: _nll(scores, y, math.exp(log_temperature)),
        bounds=(math.log(0.05), math.log(20.0)),
        method="bounded",
        options={"xatol": 1e-7},
    )
    if not result.success or not math.isfinite(float(result.fun)):
        raise RuntimeError("Temperature optimization did not converge")
    return float(math.exp(result.x))


def calibrate_on_domain(bundle, frame):
    """Soften scores when a disjoint target-domain split calls for it."""
    scores = bundle.base_model.decision_function(frame.text.tolist())
    fitted = fit_temperature(scores, frame.intent, bundle.classes_)
    applied = max(bundle.model.temperature, fitted)
    bundle.model = TemperatureProbabilityModel(bundle.base_model, applied)
    return fitted, applied


def fit_calibrated_bundle(name, train, calibration, *, method="sigmoid"):
    if set(train.group) & set(calibration.group):
        raise AssertionError("Calibration groups overlap fitting groups")
    if set(train.intent) != set(calibration.intent) or set(train.intent) != set(INTENTS):
        raise ValueError("Calibration and fitting data must contain all 27 Bitext intents")
    base = fit_model(name, train)
    with threadpool_limits(limits=1):
        texts, labels = calibration.text.tolist(), calibration.intent.tolist()
        if method == "temperature":
            temperature = fit_temperature(base.decision_function(texts), labels, base.classes_)
            calibrated = TemperatureProbabilityModel(base, temperature)
        elif method == "sigmoid":
            calibrated = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid", ensemble="auto")
            calibrated.fit(texts, labels)
        else:
            raise ValueError(f"Unknown calibration method: {method}")
    ref = normalize(base[:-1].transform(train.text.tolist()), norm="l2", copy=True)
    if sparse.issparse(ref):ref=ref.tocsr()
    # Novelty uses an independent train-fitted char space, not MiniLM confidence.
    novelty = TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5),
                              preprocessor=preprocess,lowercase=False,
                              min_df=1,max_features=90000,sublinear_tf=True)
    novelty_matrix = normalize(novelty.fit_transform(train.text.tolist()),copy=False).tocsr()
    # References use the exact labelled training partition for this artifact.
    features = base.named_steps["features"]
    if hasattr(features, "cache_results"):
        # The fitted MiniLM pipeline serves raw text without retaining per-ticket embeddings.
        features.cache_results = False
        from .semantic_encoder import clear_embedding_cache

        clear_embedding_cache()
    return IntentClassifierBundle(calibrated,base,ref,name,
                        reference_texts=train.text.tolist(),
                        reference_intents=train.intent.tolist(),
                        novelty_vectorizer=novelty,novelty_matrix=novelty_matrix)
