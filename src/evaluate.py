from __future__ import annotations

from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from .metrics import compute_classification_metrics


def find_best_threshold(
    labels: list[int],
    positive_probs: list[float],
    search_min: float,
    search_max: float,
    search_step: float,
) -> tuple[float, dict[str, float], list[int]]:
    thresholds = np.arange(search_min, search_max + (search_step / 2.0), search_step)
    best_threshold = 0.5
    best_metrics: dict[str, float] | None = None
    best_preds: list[int] | None = None

    for threshold in thresholds:
        preds = [1 if prob >= float(threshold) else 0 for prob in positive_probs]
        metrics = compute_classification_metrics(labels, preds)
        if best_metrics is None:
            best_threshold = float(threshold)
            best_metrics = metrics
            best_preds = preds
            continue

        if metrics["f1"] > best_metrics["f1"]:
            best_threshold = float(threshold)
            best_metrics = metrics
            best_preds = preds
            continue
        if metrics["f1"] == best_metrics["f1"] and metrics["recall"] > best_metrics["recall"]:
            best_threshold = float(threshold)
            best_metrics = metrics
            best_preds = preds
            continue

    assert best_metrics is not None
    assert best_preds is not None
    return best_threshold, best_metrics, best_preds


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: Any,
    device: str,
    class_weights: torch.Tensor | None = None,
    decision_threshold: float = 0.5,
    use_threshold_tuning: bool = False,
    threshold_search_min: float = 0.3,
    threshold_search_max: float = 0.7,
    threshold_search_step: float = 0.02,
    return_predictions: bool = False,
) -> tuple[dict[str, float], dict[str, Any]]:
    model.eval()
    all_labels: list[int] = []
    all_positive_probs: list[float] = []
    all_meta: list[dict[str, Any]] = []
    total_loss = 0.0
    total_steps = 0

    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        batch = {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            target_mask=batch["target_mask"],
            target_pos_ids=batch["target_pos_ids"],
            target_fgpos_ids=batch["target_fgpos_ids"],
            node_input_ids=batch["node_input_ids"],
            node_attention_mask=batch["node_attention_mask"],
            node_type_ids=batch["node_type_ids"],
            node_context_masks=batch["node_context_masks"],
            node_sample_indices=batch["node_sample_indices"],
            edge_index=batch["edge_index"],
            edge_type=batch["edge_type"],
            target_node_indices=batch["target_node_indices"],
            wordnet_input_ids=batch["wordnet_input_ids"],
            wordnet_attention_mask=batch["wordnet_attention_mask"],
            wordnet_available_mask=batch["wordnet_available_mask"],
            labels=batch["labels"],
            class_weights=class_weights,
        )

        total_loss += outputs["loss"].item()
        total_steps += 1
        all_labels.extend(batch["labels"].cpu().tolist())
        positive_probs = torch.softmax(outputs["logits"], dim=-1)[:, 1]
        all_positive_probs.extend(positive_probs.cpu().tolist())
        all_meta.extend(batch["meta"])

    if use_threshold_tuning:
        best_threshold, metrics, preds = find_best_threshold(
            labels=all_labels,
            positive_probs=all_positive_probs,
            search_min=threshold_search_min,
            search_max=threshold_search_max,
            search_step=threshold_search_step,
        )
        metrics["decision_threshold"] = best_threshold
    else:
        preds = [1 if prob >= decision_threshold else 0 for prob in all_positive_probs]
        metrics = compute_classification_metrics(all_labels, preds)
        metrics["decision_threshold"] = decision_threshold

    metrics["loss"] = total_loss / max(total_steps, 1)

    false_negatives = []
    false_positives = []
    for meta, label, prob, pred in zip(all_meta, all_labels, all_positive_probs, preds):
        record = {
            "sentence": meta["sentence"],
            "target_word": meta["target_word"],
            "word_index": meta["word_index"],
            "gold_label": "metaphor" if label == 1 else "literal",
            "pred_label": "metaphor" if pred == 1 else "literal",
            "metaphor_probability": float(prob),
        }
        if label == 1 and pred == 0:
            false_negatives.append(record)
        elif label == 0 and pred == 1:
            false_positives.append(record)

    error_analysis = {
        "decision_threshold": metrics["decision_threshold"],
        "false_negative_count": len(false_negatives),
        "false_positive_count": len(false_positives),
        "false_negatives": false_negatives,
        "false_positives": false_positives,
    }
    if return_predictions:
        error_analysis["labels"] = all_labels
        error_analysis["positive_probs"] = all_positive_probs
    return metrics, error_analysis
