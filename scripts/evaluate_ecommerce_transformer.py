"""Fine-tune the frozen Bitext-only transformer and score the locked challenge once."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.preprocessing import normalize
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from support_router.rules import detect_signals  # noqa: E402
from support_router.taxonomy import INTENTS  # noqa: E402
from support_router.text import preprocess  # noqa: E402

MODEL_ID = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
LOCKED_CSV_SHA256 = "ef8565a3a3f3f4f6f595c961d4e480e9781f132784320a64e819b61591a3f45c"
SEED, MAX_LENGTH, BATCH_SIZE, EPOCHS = 42, 128, 16, 3
LEARNING_RATE, WEIGHT_DECAY = 2e-5, 0.01
CONFIDENCE_FLOOR, SIMILARITY_FLOOR, MARGIN_FLOOR = 0.88, 0.475, 0.80


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(root: Path, name: str, manifest: dict) -> pd.DataFrame:
    path = root / f"{name}.csv"
    if sha256(path) != manifest["splits"][name]["sha256"]:
        raise ValueError(f"{name} split hash does not match split_manifest.json")
    return pd.read_csv(path, keep_default_na=False)


def encode_texts(tokenizer, texts: list[str]) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        [preprocess(text) for text in texts], max_length=MAX_LENGTH,
        truncation=True, padding="max_length", return_tensors="pt",
    )
    return {key: value for key, value in encoded.items() if key in {"input_ids", "attention_mask"}}


def logits_for(model, tensors: dict[str, torch.Tensor], device: torch.device) -> np.ndarray:
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(tensors["input_ids"]), BATCH_SIZE):
            batch = {key: value[start:start + BATCH_SIZE].to(device) for key, value in tensors.items()}
            output.append(model(**batch).logits.detach().cpu().numpy())
    return np.concatenate(output, axis=0)


def probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    def nll(temperature: float) -> float:
        p = probabilities(logits, temperature)
        return float(-np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1)).mean())
    result = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded", options={"xatol": 1e-5})
    if not result.success or not np.isfinite(result.x):
        raise RuntimeError("Temperature calibration failed")
    return float(result.x)


def margins(p: np.ndarray) -> np.ndarray:
    top = np.partition(p, -2, axis=1)[:, -2:]
    return top.max(axis=1) - top.min(axis=1)


def main() -> None:
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("This recipe requires Python 3.11")
    if torch.__version__.split("+", 1)[0] != "2.15.0" or transformers.__version__ != "5.25.1":
        raise RuntimeError(f"Expected torch 2.15.0 / transformers 5.25.1, got {torch.__version__} / {transformers.__version__}")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))

    data_dir = ROOT / "data" / "processed" / "intent_v1"
    manifest = json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    train = read_split(data_dir, "train", manifest)
    validation = read_split(data_dir, "val", manifest)
    calibration = read_split(data_dir, "calibration", manifest)
    if set(train.intent) != set(INTENTS) or set(validation.intent) != set(INTENTS) or set(calibration.intent) != set(INTENTS):
        raise ValueError("All Bitext splits must contain the full taxonomy")
    if set(train.group) & (set(validation.group) | set(calibration.group)):
        raise ValueError("Bitext train groups overlap validation or calibration")
    label_to_id = {label: i for i, label in enumerate(INTENTS)}
    train_y = torch.tensor([label_to_id[label] for label in train.intent], dtype=torch.long)
    val_y = np.array([label_to_id[label] for label in validation.intent], dtype=np.int64)
    cal_y = np.array([label_to_id[label] for label in calibration.intent], dtype=np.int64)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, num_labels=len(INTENTS),
        id2label={i: label for i, label in enumerate(INTENTS)}, label2id=label_to_id,
    )
    train_x = encode_texts(tokenizer, train.text.tolist())
    val_x = encode_texts(tokenizer, validation.text.tolist())
    cal_x = encode_texts(tokenizer, calibration.text.tolist())
    dataset = TensorDataset(train_x["input_ids"], train_x["attention_mask"], train_y)
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator, num_workers=0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(loader) * EPOCHS
    warmup_steps = int(total_steps * 0.10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / max(1, warmup_steps),
                                    max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps)))
    )
    best_state, best_f1, best_epoch = None, -1.0, None
    epoch_metrics = []
    started = time.perf_counter()
    for epoch in range(EPOCHS):
        model.train()
        for input_ids, attention_mask, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            batch = {"input_ids": input_ids.to(device), "attention_mask": attention_mask.to(device),
                     "labels": labels.to(device)}
            model(**batch).loss.backward()
            optimizer.step()
            scheduler.step()
        val_logits = logits_for(model, val_x, device)
        val_pred = val_logits.argmax(axis=1)
        macro_f1 = float(f1_score(val_y, val_pred, labels=np.arange(len(INTENTS)), average="macro", zero_division=0))
        epoch_metrics.append({"epoch": epoch + 1, "validation_macro_f1": macro_f1})
        if macro_f1 > best_f1:
            best_f1, best_epoch = macro_f1, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
    train_seconds = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(best_state)
    cal_logits = logits_for(model, cal_x, device)
    temperature = fit_temperature(cal_logits, cal_y)

    # The external file is first opened only after training, validation selection,
    # and calibration are fixed.
    locked_path = ROOT / "data" / "eval" / "ecommerce_external_locked.csv"
    if sha256(locked_path) != LOCKED_CSV_SHA256:
        raise RuntimeError("Locked ecommerce CSV hash mismatch")
    locked = pd.read_csv(locked_path, keep_default_na=False)
    if len(locked) != 1190 or locked.example_id.nunique() != 1190:
        raise RuntimeError("Locked ecommerce row/group count changed")
    ext_x = encode_texts(tokenizer, locked.prompt.tolist())
    ext_logits = logits_for(model, ext_x, device)
    ext_p = probabilities(ext_logits, temperature)
    gold = locked.gold_intent.to_numpy(dtype=str)
    is_id, is_ood = np.isin(gold, INTENTS), gold == "OOD"
    is_ambiguous = gold == "AMBIGUOUS"
    predictions = np.asarray(INTENTS)[ext_p.argmax(axis=1)]
    confidence, margin = ext_p.max(axis=1), margins(ext_p)
    review = np.asarray([
        bool((flags := detect_signals(text))["risk_flags"] or flags["input_reasons"])
        for text in locked.prompt.tolist()
    ])
    train_similarity_vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), preprocessor=preprocess,
        lowercase=False, min_df=1, max_features=90000, sublinear_tf=True,
    )
    train_matrix = normalize(train_similarity_vectorizer.fit_transform(train.text.tolist()), copy=False).tocsr()
    ext_matrix = normalize(train_similarity_vectorizer.transform(locked.prompt.tolist()), copy=False)
    similarity_product = ext_matrix @ train_matrix.T
    similarity = np.asarray(similarity_product.max(axis=1).toarray()).ravel()
    accepted = ((confidence >= CONFIDENCE_FLOOR) & (similarity >= SIMILARITY_FLOOR)
                & (margin >= MARGIN_FLOOR) & ~review)
    correct = is_id & (predictions == gold)
    accepted_correct = accepted & correct
    valid = is_id | is_ood
    metrics = {
        "gold_counts": {"in_scope": int(is_id.sum()), "OOD": int(is_ood.sum()), "AMBIGUOUS": int(is_ambiguous.sum())},
        "in_scope_accuracy": float(accuracy_score(gold[is_id], predictions[is_id])),
        "in_scope_macro_f1_observed_labels": float(f1_score(gold[is_id], predictions[is_id],
                                                               labels=sorted(set(gold[is_id])), average="macro", zero_division=0)),
        "observed_intent_count": int(len(set(gold[is_id]))),
        "classification_report": classification_report(gold[is_id], predictions[is_id],
            labels=sorted(set(gold[is_id])), output_dict=True, zero_division=0),
        "ood_similarity_reject_recall": float(((similarity < SIMILARITY_FLOOR) & is_ood).sum() / is_ood.sum()),
        "ood_similarity_reject_rate_in_scope": float(((similarity < SIMILARITY_FLOOR) & is_id).sum() / is_id.sum()),
        "ood_auroc_1_minus_confidence": float(roc_auc_score(is_ood[valid], 1 - confidence[valid])),
        "ood_auto_accept_count": int((accepted & is_ood).sum()),
        "ood_false_accept_rate": float((accepted & is_ood).sum() / is_ood.sum()),
        "auto_accept": {
            "thresholds": {"confidence": CONFIDENCE_FLOOR, "char_train_similarity": SIMILARITY_FLOOR,
                           "top_two_margin": MARGIN_FLOOR, "risk_or_input_flags_force_review": True},
            "accepted_count": int(accepted.sum()), "coverage": float(accepted.mean()),
            "accepted_in_scope_count": int((accepted & is_id).sum()),
            "correct_accepted_count": int(accepted_correct.sum()),
            "precision_correct_in_scope": float(accepted_correct.sum() / accepted.sum()) if accepted.any() else None,
            "in_scope_accuracy_when_accepted": float(accepted_correct.sum() / (accepted & is_id).sum()) if (accepted & is_id).any() else None,
            "accepted_ambiguous_count": int((accepted & is_ambiguous).sum()),
        },
        "manual_review_flag_count": int(review.sum()),
    }
    out_dir = ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "ecommerce_transformer_predictions.csv"
    pd.DataFrame({"example_id": locked.example_id, "gold_intent": gold, "prediction": predictions,
                  "confidence": confidence, "top_two_margin": margin, "train_similarity": similarity,
                  "manual_review": review, "auto_accept": accepted,
                  "correct_in_scope": correct}).to_csv(pred_path, index=False, lineterminator="\n")
    report = {
        "model": MODEL_ID, "revision": MODEL_REVISION, "torch": torch.__version__,
        "transformers": transformers.__version__, "python": sys.version.split()[0],
        "seed": SEED, "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        "warmup_fraction": 0.10, "selection_metric": "Bitext validation macro-F1 over all taxonomy intents",
        "epoch_metrics": epoch_metrics, "selected_epoch": best_epoch, "selected_validation_macro_f1": best_f1,
        "temperature": temperature, "training_seconds": train_seconds,
        "bitext_split_hashes": {key: value["sha256"] for key, value in manifest["splits"].items()},
        "locked_csv_sha256": LOCKED_CSV_SHA256,
        "evaluation_policy": "one-shot; training, checkpoint selection and temperature calibration use only Bitext splits",
        "metrics": metrics, "prediction_csv": pred_path.name, "prediction_csv_sha256": sha256(pred_path),
    }
    report_path = out_dir / "ecommerce_transformer_eval.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "predictions": str(pred_path), "selected_epoch": best_epoch,
                      "temperature": temperature, "metrics": {key: value for key, value in metrics.items()
                                                                  if not isinstance(value, dict) or key == "auto_accept"}},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
