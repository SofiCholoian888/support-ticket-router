"""Local BGE-small-en-v1.5 inference for the retail classifier."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .paths import encoder_dir
from .utils import sha256_file

REVISION = "ea104dacec62c0de699686887e3f920caeb4f3e3"
FILES = {"model.onnx": "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
         "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"}


@lru_cache(maxsize=1)
def _engine(directory):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    for filename, digest in FILES.items():
        if sha256_file(directory / filename) != digest:
            raise ValueError(f"BGE encoder checksum mismatch for {filename}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    return session, tokenizer, [node.name for node in session.get_inputs()]


class BgeSentenceEncoder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.n_features_out_ = 384
        return self

    def transform(self, X):
        directory = encoder_dir() / "bge"
        session, tokenizer, names = _engine(directory.resolve())
        vectors = []
        for text in X:
            tokens = tokenizer.encode(text)
            values = {"input_ids": tokens.ids, "attention_mask": tokens.attention_mask, "token_type_ids": tokens.type_ids}
            inputs = {k: np.asarray([values[k]], dtype=np.int64) for k in names}
            cls = session.run(["last_hidden_state"], inputs)[0][0, 0]
            vectors.append(cls / max(np.linalg.norm(cls), 1e-9))
        return np.stack(vectors) if vectors else np.empty((0, 384), dtype=np.float32)
