from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Post-hoc ensemble search over saved THMN prediction artifacts. "
            "This script does not train models; it only reads predictions_seed*.npz files."
        )
    )
    parser.add_argument(
        "--results_dir",
        type=Path,
        required=True,
        help="Directory containing predictions_seed*.npz artifacts.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        required=True,
        help="Seed artifacts to load from results_dir, e.g. --seeds 13 21 42 7 100.",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=None,
        help="Where to save JSON summary. Defaults to results_dir/posthoc_ensemble_search.json.",
    )
    parser.add_argument("--threshold_min", type=float, default=0.20)
    parser.add_argument("--threshold_max", type=float, default=0.70)
    parser.add_argument(
        "--threshold_step",
        type=float,
        default=0.001,
        help="Fine threshold step used by post-hoc search.",
    )
    parser.add_argument("--min_subset_size", type=int, default=2)
    parser.add_argument("--max_subset_size", type=int, default=None)
    parser.add_argument(
        "--weight_step",
        type=float,
        default=0.10,
        help=(
            "Grid step for weighted ensemble. 0.10 is usually enough for screening; "
            "0.05 is finer but much slower for many seeds."
        ),
    )
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument(
        "--run_pos_thresholds",
        action="store_true",
        help="Also search separate validation thresholds by target POS group.",
    )
    parser.add_argument(
        "--run_pos_analysis",
        action="store_true",
        help=(
            "Also report per-POS precision/recall/F1 using each model's globally selected "
            "validation threshold. This is for fine-grained analysis, not threshold tuning."
        ),
    )
    parser.add_argument(
        "--pos_analysis_output_path",
        type=Path,
        default=None,
        help=(
            "Optional CSV path for the per-POS analysis table. Defaults to "
            "<output_path_stem>_pos_analysis.csv when --run_pos_analysis is enabled."
        ),
    )
    parser.add_argument("--data_dir", type=Path, default=Path("data/VUA20"))
    parser.add_argument("--split_seed", type=int, default=13)
    parser.add_argument("--validation_ratio", type=float, default=0.10)
    parser.add_argument(
        "--validation_split_unit",
        choices=["row", "sentence"],
        default="sentence",
    )
    parser.add_argument(
        "--pos_column",
        choices=["POS", "FGPOS"],
        default="POS",
        help="Column used for POS-specific threshold search.",
    )
    parser.add_argument(
        "--min_pos_group_samples",
        type=int,
        default=50,
        help="Small POS groups fall back to the global threshold.",
    )
    return parser.parse_args()


def classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    labels = labels.astype(np.int64)
    predictions = predictions.astype(np.int64)
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(labels) if len(labels) else 0.0
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def classification_metrics_with_counts(labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    labels = labels.astype(np.int64)
    predictions = predictions.astype(np.int64)
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    tn = int(np.sum((labels == 0) & (predictions == 0)))

    metrics = classification_metrics(labels, predictions)
    return {
        "count": int(len(labels)),
        "positive_count": int(np.sum(labels == 1)),
        "negative_count": int(np.sum(labels == 0)),
        "predicted_positive_count": int(np.sum(predictions == 1)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        **metrics,
    }


def threshold_grid(search_min: float, search_max: float, search_step: float) -> np.ndarray:
    if search_step <= 0:
        raise ValueError("threshold_step must be positive")
    thresholds = np.arange(search_min, search_max + (search_step / 2.0), search_step, dtype=np.float64)
    return np.round(thresholds, 10)


def find_best_threshold_fast(
    labels: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[float, dict[str, float], np.ndarray]:
    labels = labels.astype(np.int64)
    probs = probs.astype(np.float64)
    order = np.argsort(probs)
    sorted_probs = probs[order]
    sorted_labels = labels[order]
    cumulative_pos = np.concatenate(([0], np.cumsum(sorted_labels)))

    total = len(labels)
    total_pos = int(cumulative_pos[-1])
    threshold_indices = np.searchsorted(sorted_probs, thresholds, side="left")

    predicted_pos = total - threshold_indices
    true_pos = total_pos - cumulative_pos[threshold_indices]
    false_pos = predicted_pos - true_pos
    false_neg = total_pos - true_pos
    true_neg = total - total_pos - false_pos

    precision = np.divide(
        true_pos,
        true_pos + false_pos,
        out=np.zeros_like(true_pos, dtype=np.float64),
        where=(true_pos + false_pos) != 0,
    )
    recall = np.divide(
        true_pos,
        true_pos + false_neg,
        out=np.zeros_like(true_pos, dtype=np.float64),
        where=(true_pos + false_neg) != 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision, dtype=np.float64),
        where=(precision + recall) != 0,
    )
    accuracy = (true_pos + true_neg) / total if total else np.zeros_like(f1)

    best_f1 = float(np.max(f1))
    candidate_indices = np.flatnonzero(np.isclose(f1, best_f1, rtol=0.0, atol=1e-12))
    best_recall = float(np.max(recall[candidate_indices]))
    candidate_indices = candidate_indices[np.isclose(recall[candidate_indices], best_recall, rtol=0.0, atol=1e-12)]
    best_idx = int(candidate_indices[0])
    best_threshold = float(thresholds[best_idx])
    predictions = (probs >= best_threshold).astype(np.int64)
    metrics = {
        "accuracy": float(accuracy[best_idx]),
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "f1": float(f1[best_idx]),
        "decision_threshold": best_threshold,
    }
    return best_threshold, metrics, predictions


def evaluate_probs(
    selection_labels: np.ndarray,
    selection_probs: np.ndarray,
    test_labels: np.ndarray,
    test_probs: np.ndarray,
    thresholds: np.ndarray,
) -> dict[str, Any]:
    best_threshold, selection_metrics, _ = find_best_threshold_fast(selection_labels, selection_probs, thresholds)
    test_predictions = (test_probs >= best_threshold).astype(np.int64)
    test_metrics = classification_metrics(test_labels, test_predictions)
    test_metrics["decision_threshold"] = best_threshold
    return {
        "selection_metrics": selection_metrics,
        "test_metrics": test_metrics,
    }


def load_prediction_artifacts(results_dir: Path, seeds: list[int]) -> dict[str, Any]:
    selection_labels: np.ndarray | None = None
    test_labels: np.ndarray | None = None
    selection_split: str | None = None
    selection_probs: list[np.ndarray] = []
    test_probs: list[np.ndarray] = []

    for seed in seeds:
        artifact_path = results_dir / f"predictions_seed{seed}.npz"
        if not artifact_path.exists():
            raise FileNotFoundError(f"Missing prediction artifact: {artifact_path}")
        with np.load(artifact_path, allow_pickle=False) as artifact:
            artifact_selection_split = str(artifact["selection_split"].item())
            artifact_selection_labels = artifact["selection_labels"].astype(np.int64)
            artifact_test_labels = artifact["test_labels"].astype(np.int64)
            artifact_selection_probs = artifact["selection_probs"].astype(np.float64)
            artifact_test_probs = artifact["test_probs"].astype(np.float64)

        if artifact_selection_split == "test":
            raise ValueError("Refusing to tune post-hoc ensemble thresholds on the test split.")
        if selection_split is None:
            selection_split = artifact_selection_split
        elif selection_split != artifact_selection_split:
            raise ValueError("All artifacts must use the same selection split.")

        if selection_labels is None:
            selection_labels = artifact_selection_labels
            test_labels = artifact_test_labels
        else:
            if not np.array_equal(selection_labels, artifact_selection_labels):
                raise ValueError(f"Selection labels differ for seed {seed}.")
            if not np.array_equal(test_labels, artifact_test_labels):
                raise ValueError(f"Test labels differ for seed {seed}.")

        selection_probs.append(artifact_selection_probs)
        test_probs.append(artifact_test_probs)

    assert selection_labels is not None
    assert test_labels is not None
    assert selection_split is not None
    return {
        "selection_split": selection_split,
        "selection_labels": selection_labels,
        "test_labels": test_labels,
        "selection_probs": np.stack(selection_probs, axis=0),
        "test_probs": np.stack(test_probs, axis=0),
    }


def compact_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "members": candidate["members"],
        "weights": candidate.get("weights"),
        "selection_metrics": candidate["selection_metrics"],
        "test_metrics": candidate["test_metrics"],
    }


def search_subsets(
    seeds: list[int],
    selection_labels: np.ndarray,
    selection_prob_matrix: np.ndarray,
    test_labels: np.ndarray,
    test_prob_matrix: np.ndarray,
    thresholds: np.ndarray,
    min_subset_size: int,
    max_subset_size: int,
    top_k: int,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for subset_size in range(min_subset_size, max_subset_size + 1):
        for indices in itertools.combinations(range(len(seeds)), subset_size):
            selection_probs = np.mean(selection_prob_matrix[list(indices)], axis=0)
            test_probs = np.mean(test_prob_matrix[list(indices)], axis=0)
            metrics = evaluate_probs(selection_labels, selection_probs, test_labels, test_probs, thresholds)
            candidates.append(
                {
                    "members": [seeds[index] for index in indices],
                    **metrics,
                }
            )
    candidates.sort(
        key=lambda item: (
            item["selection_metrics"]["f1"],
            item["selection_metrics"]["recall"],
            item["test_metrics"]["f1"],
        ),
        reverse=True,
    )
    return [compact_candidate(candidate) for candidate in candidates[:top_k]]


def generate_weight_grid(num_members: int, step: float) -> list[np.ndarray]:
    if step <= 0.0 or step > 1.0:
        raise ValueError("weight_step must be in (0, 1]")
    units = int(round(1.0 / step))
    if not np.isclose(units * step, 1.0):
        raise ValueError("weight_step must divide 1.0 cleanly, e.g. 0.1, 0.05, 0.025")

    def compositions(total: int, parts: int):
        if parts == 1:
            yield (total,)
            return
        for value in range(total + 1):
            for suffix in compositions(total - value, parts - 1):
                yield (value, *suffix)

    return [np.asarray(composition, dtype=np.float64) / units for composition in compositions(units, num_members)]


def search_weights(
    seeds: list[int],
    selection_labels: np.ndarray,
    selection_prob_matrix: np.ndarray,
    test_labels: np.ndarray,
    test_prob_matrix: np.ndarray,
    thresholds: np.ndarray,
    weight_step: float,
    top_k: int,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for weights in generate_weight_grid(len(seeds), weight_step):
        if not np.any(weights > 0):
            continue
        selection_probs = weights @ selection_prob_matrix
        test_probs = weights @ test_prob_matrix
        metrics = evaluate_probs(selection_labels, selection_probs, test_labels, test_probs, thresholds)
        candidates.append(
            {
                "members": [seed for seed, weight in zip(seeds, weights) if weight > 0],
                "weights": {str(seed): float(weight) for seed, weight in zip(seeds, weights) if weight > 0},
                **metrics,
            }
        )
    candidates.sort(
        key=lambda item: (
            item["selection_metrics"]["f1"],
            item["selection_metrics"]["recall"],
            item["test_metrics"]["f1"],
        ),
        reverse=True,
    )
    return [compact_candidate(candidate) for candidate in candidates[:top_k]]


def split_train_validation(
    train_df: pd.DataFrame,
    seed: int,
    validation_ratio: float,
    split_unit: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if split_unit == "row":
        split_kwargs: dict[str, Any] = {
            "test_size": validation_ratio,
            "random_state": seed,
            "shuffle": True,
        }
        if train_df["label"].nunique() > 1:
            split_kwargs["stratify"] = train_df["label"]
        try:
            train_split, val_split = train_test_split(train_df, **split_kwargs)
        except ValueError:
            split_kwargs.pop("stratify", None)
            train_split, val_split = train_test_split(train_df, **split_kwargs)
        return train_split.reset_index(drop=True), val_split.reset_index(drop=True)

    group_key = "index" if "index" in train_df.columns else "sentence"
    group_df = train_df.groupby(group_key, as_index=False)["label"].max()
    split_kwargs = {
        "test_size": validation_ratio,
        "random_state": seed,
        "shuffle": True,
    }
    if group_df["label"].nunique() > 1:
        split_kwargs["stratify"] = group_df["label"]
    try:
        train_groups, val_groups = train_test_split(group_df, **split_kwargs)
    except ValueError:
        split_kwargs.pop("stratify", None)
        train_groups, val_groups = train_test_split(group_df, **split_kwargs)

    train_values = set(train_groups[group_key].tolist())
    val_values = set(val_groups[group_key].tolist())
    train_split = train_df[train_df[group_key].isin(train_values)]
    val_split = train_df[train_df[group_key].isin(val_values)]
    return train_split.reset_index(drop=True), val_split.reset_index(drop=True)


def canonical_pos(value: Any) -> str:
    text = str(value).upper()
    if text in {"NOUN", "VERB", "ADJ", "ADV"}:
        return text
    if text.startswith("N"):
        return "NOUN"
    if text.startswith("V"):
        return "VERB"
    if text.startswith("J"):
        return "ADJ"
    if text.startswith("R"):
        return "ADV"
    return "OTHER"


def load_pos_vectors(
    data_dir: Path,
    selection_split: str,
    split_seed: int,
    validation_ratio: float,
    validation_split_unit: str,
    pos_column: str,
    selection_labels: np.ndarray,
    test_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train_df = pd.read_csv(data_dir / "train.tsv", sep="\t")
    test_df = pd.read_csv(data_dir / "test.tsv", sep="\t")
    train_df["label"] = pd.to_numeric(train_df["label"], errors="raise").astype(int)
    test_df["label"] = pd.to_numeric(test_df["label"], errors="raise").astype(int)
    if pos_column not in train_df.columns or pos_column not in test_df.columns:
        raise ValueError(f"Missing POS column {pos_column!r} in VUA20 TSV files.")

    if selection_split == "validation":
        _, selection_df = split_train_validation(train_df, split_seed, validation_ratio, validation_split_unit)
    elif selection_split == "dev":
        dev_path = data_dir / "dev.tsv"
        if not dev_path.exists():
            raise FileNotFoundError(f"Prediction artifacts use a dev selection split, but {dev_path} does not exist.")
        selection_df = pd.read_csv(dev_path, sep="\t")
        selection_df["label"] = pd.to_numeric(selection_df["label"], errors="raise").astype(int)
        if pos_column not in selection_df.columns:
            raise ValueError(f"Missing POS column {pos_column!r} in {dev_path}.")
    else:
        raise ValueError(f"Unsupported selection split for POS reconstruction: {selection_split!r}")

    selection_labels_from_tsv = selection_df["label"].to_numpy(dtype=np.int64)
    loaded_test_labels = test_df["label"].to_numpy(dtype=np.int64)
    if not np.array_equal(selection_labels, selection_labels_from_tsv):
        raise ValueError("Validation labels reconstructed from TSV do not match prediction artifact labels.")
    if not np.array_equal(test_labels, loaded_test_labels):
        raise ValueError("Test labels reconstructed from TSV do not match prediction artifact labels.")

    selection_pos = selection_df[pos_column].fillna("UNK").map(canonical_pos).to_numpy(dtype=str)
    test_pos = test_df[pos_column].fillna("UNK").map(canonical_pos).to_numpy(dtype=str)
    return selection_pos, test_pos


def evaluate_fixed_threshold_by_pos(
    labels: np.ndarray,
    probs: np.ndarray,
    pos: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = (probs >= threshold).astype(np.int64)
    groups: dict[str, Any] = {}
    preferred_order = ["VERB", "NOUN", "ADJ", "ADV", "OTHER"]
    observed_groups = sorted(set(pos.tolist()))
    ordered_groups = [group for group in preferred_order if group in observed_groups]
    ordered_groups.extend(group for group in observed_groups if group not in ordered_groups)

    for group in ordered_groups:
        mask = pos == group
        if int(mask.sum()) == 0:
            continue
        groups[group] = classification_metrics_with_counts(labels[mask], predictions[mask])

    return {
        "decision_threshold": float(threshold),
        "overall": classification_metrics_with_counts(labels, predictions),
        "by_pos": groups,
    }


def evaluate_candidate_by_pos(
    selection_labels: np.ndarray,
    selection_probs: np.ndarray,
    selection_pos: np.ndarray,
    test_labels: np.ndarray,
    test_probs: np.ndarray,
    test_pos: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    return {
        "decision_threshold": float(threshold),
        "selection": evaluate_fixed_threshold_by_pos(
            selection_labels,
            selection_probs,
            selection_pos,
            threshold,
        ),
        "test": evaluate_fixed_threshold_by_pos(
            test_labels,
            test_probs,
            test_pos,
            threshold,
        ),
    }


def flatten_pos_analysis_rows(pos_analysis: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_name, model_result in pos_analysis.items():
        if not isinstance(model_result, dict):
            continue
        members = model_result.get("members")
        weights = model_result.get("weights")
        for split_name in ("selection", "test"):
            split_result = model_result.get(split_name)
            if not isinstance(split_result, dict):
                continue
            threshold = split_result.get("decision_threshold", model_result.get("decision_threshold"))
            for pos_group, metrics in split_result.get("by_pos", {}).items():
                rows.append(
                    {
                        "model": model_name,
                        "split": split_name,
                        "pos": pos_group,
                        "members": " ".join(map(str, members)) if members is not None else "",
                        "weights": json.dumps(weights, ensure_ascii=False) if weights is not None else "",
                        "decision_threshold": threshold,
                        **metrics,
                    }
                )
    return rows


def evaluate_pos_thresholds(
    selection_labels: np.ndarray,
    selection_probs: np.ndarray,
    selection_pos: np.ndarray,
    test_labels: np.ndarray,
    test_probs: np.ndarray,
    test_pos: np.ndarray,
    thresholds: np.ndarray,
    min_group_samples: int,
) -> dict[str, Any]:
    global_threshold, global_selection_metrics, _ = find_best_threshold_fast(
        selection_labels,
        selection_probs,
        thresholds,
    )
    group_thresholds: dict[str, float] = {}
    group_selection_metrics: dict[str, Any] = {}
    for group in sorted(set(selection_pos.tolist()) | set(test_pos.tolist())):
        mask = selection_pos == group
        group_labels = selection_labels[mask]
        group_probs = selection_probs[mask]
        if (
            int(mask.sum()) < min_group_samples
            or len(np.unique(group_labels)) < 2
        ):
            group_thresholds[group] = float(global_threshold)
            group_selection_metrics[group] = {
                "fallback_to_global": True,
                "count": int(mask.sum()),
                "positive_count": int(group_labels.sum()) if len(group_labels) else 0,
                "decision_threshold": float(global_threshold),
            }
            continue
        group_threshold, group_metrics, _ = find_best_threshold_fast(group_labels, group_probs, thresholds)
        group_thresholds[group] = float(group_threshold)
        group_selection_metrics[group] = {
            "fallback_to_global": False,
            "count": int(mask.sum()),
            "positive_count": int(group_labels.sum()),
            **group_metrics,
        }

    selection_predictions = np.zeros_like(selection_labels, dtype=np.int64)
    test_predictions = np.zeros_like(test_labels, dtype=np.int64)
    for group, threshold in group_thresholds.items():
        selection_mask = selection_pos == group
        test_mask = test_pos == group
        selection_predictions[selection_mask] = (selection_probs[selection_mask] >= threshold).astype(np.int64)
        test_predictions[test_mask] = (test_probs[test_mask] >= threshold).astype(np.int64)

    selection_metrics = classification_metrics(selection_labels, selection_predictions)
    test_metrics = classification_metrics(test_labels, test_predictions)
    return {
        "global_threshold": float(global_threshold),
        "global_selection_metrics": global_selection_metrics,
        "thresholds_by_pos": group_thresholds,
        "selection_metrics_by_pos": group_selection_metrics,
        "selection_metrics": selection_metrics,
        "test_metrics": test_metrics,
    }


def main() -> None:
    args = parse_args()
    output_path = args.output_path or (args.results_dir / "posthoc_ensemble_search.json")
    max_subset_size = args.max_subset_size or len(args.seeds)
    max_subset_size = min(max_subset_size, len(args.seeds))

    artifacts = load_prediction_artifacts(args.results_dir, args.seeds)
    thresholds = threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)

    selection_labels = artifacts["selection_labels"]
    test_labels = artifacts["test_labels"]
    selection_prob_matrix = artifacts["selection_probs"]
    test_prob_matrix = artifacts["test_probs"]

    all_mean_selection_probs = np.mean(selection_prob_matrix, axis=0)
    all_mean_test_probs = np.mean(test_prob_matrix, axis=0)
    all_member_mean = evaluate_probs(
        selection_labels,
        all_mean_selection_probs,
        test_labels,
        all_mean_test_probs,
        thresholds,
    )

    top_subsets = search_subsets(
        args.seeds,
        selection_labels,
        selection_prob_matrix,
        test_labels,
        test_prob_matrix,
        thresholds,
        args.min_subset_size,
        max_subset_size,
        args.top_k,
    )
    top_weighted = search_weights(
        args.seeds,
        selection_labels,
        selection_prob_matrix,
        test_labels,
        test_prob_matrix,
        thresholds,
        args.weight_step,
        args.top_k,
    )

    result: dict[str, Any] = {
        "method": "posthoc_ensemble_search",
        "selection_split": artifacts["selection_split"],
        "members": args.seeds,
        "settings": {
            "threshold_min": args.threshold_min,
            "threshold_max": args.threshold_max,
            "threshold_step": args.threshold_step,
            "min_subset_size": args.min_subset_size,
            "max_subset_size": max_subset_size,
            "weight_step": args.weight_step,
            "top_k": args.top_k,
        },
        "all_member_mean": {
            "members": args.seeds,
            **all_member_mean,
        },
        "best_subset_mean": top_subsets[0] if top_subsets else None,
        "top_subsets": top_subsets,
        "best_weighted": top_weighted[0] if top_weighted else None,
        "top_weighted": top_weighted,
    }

    selection_pos = None
    test_pos = None
    if args.run_pos_thresholds or args.run_pos_analysis:
        selection_pos, test_pos = load_pos_vectors(
            args.data_dir,
            artifacts["selection_split"],
            args.split_seed,
            args.validation_ratio,
            args.validation_split_unit,
            args.pos_column,
            selection_labels,
            test_labels,
        )
    if args.run_pos_thresholds:
        assert selection_pos is not None
        assert test_pos is not None
        pos_results: dict[str, Any] = {}

        pos_results["all_member_mean"] = evaluate_pos_thresholds(
            selection_labels,
            all_mean_selection_probs,
            selection_pos,
            test_labels,
            all_mean_test_probs,
            test_pos,
            thresholds,
            args.min_pos_group_samples,
        )

        if top_subsets:
            subset_indices = [args.seeds.index(seed) for seed in top_subsets[0]["members"]]
            subset_selection_probs = np.mean(selection_prob_matrix[subset_indices], axis=0)
            subset_test_probs = np.mean(test_prob_matrix[subset_indices], axis=0)
            pos_results["best_subset_mean"] = {
                "members": top_subsets[0]["members"],
                **evaluate_pos_thresholds(
                    selection_labels,
                    subset_selection_probs,
                    selection_pos,
                    test_labels,
                    subset_test_probs,
                    test_pos,
                    thresholds,
                    args.min_pos_group_samples,
                ),
            }

        if top_weighted:
            weights = np.asarray([top_weighted[0]["weights"].get(str(seed), 0.0) for seed in args.seeds])
            weighted_selection_probs = weights @ selection_prob_matrix
            weighted_test_probs = weights @ test_prob_matrix
            pos_results["best_weighted"] = {
                "members": top_weighted[0]["members"],
                "weights": top_weighted[0]["weights"],
                **evaluate_pos_thresholds(
                    selection_labels,
                    weighted_selection_probs,
                    selection_pos,
                    test_labels,
                    weighted_test_probs,
                    test_pos,
                    thresholds,
                    args.min_pos_group_samples,
                ),
            }

        result["pos_threshold_search"] = {
            "pos_column": args.pos_column,
            "min_pos_group_samples": args.min_pos_group_samples,
            **pos_results,
        }

    if args.run_pos_analysis:
        assert selection_pos is not None
        assert test_pos is not None
        pos_analysis: dict[str, Any] = {}

        pos_analysis["all_member_mean"] = {
            "members": args.seeds,
            **evaluate_candidate_by_pos(
                selection_labels,
                all_mean_selection_probs,
                selection_pos,
                test_labels,
                all_mean_test_probs,
                test_pos,
                all_member_mean["selection_metrics"]["decision_threshold"],
            ),
        }

        if top_subsets:
            subset_indices = [args.seeds.index(seed) for seed in top_subsets[0]["members"]]
            subset_selection_probs = np.mean(selection_prob_matrix[subset_indices], axis=0)
            subset_test_probs = np.mean(test_prob_matrix[subset_indices], axis=0)
            pos_analysis["best_subset_mean"] = {
                "members": top_subsets[0]["members"],
                **evaluate_candidate_by_pos(
                    selection_labels,
                    subset_selection_probs,
                    selection_pos,
                    test_labels,
                    subset_test_probs,
                    test_pos,
                    top_subsets[0]["selection_metrics"]["decision_threshold"],
                ),
            }

        if top_weighted:
            weights = np.asarray([top_weighted[0]["weights"].get(str(seed), 0.0) for seed in args.seeds])
            weighted_selection_probs = weights @ selection_prob_matrix
            weighted_test_probs = weights @ test_prob_matrix
            pos_analysis["best_weighted"] = {
                "members": top_weighted[0]["members"],
                "weights": top_weighted[0]["weights"],
                **evaluate_candidate_by_pos(
                    selection_labels,
                    weighted_selection_probs,
                    selection_pos,
                    test_labels,
                    weighted_test_probs,
                    test_pos,
                    top_weighted[0]["selection_metrics"]["decision_threshold"],
                ),
            }

        result["pos_analysis"] = {
            "pos_column": args.pos_column,
            "description": (
                "Per-POS metrics are computed with each candidate's single globally tuned validation threshold. "
                "This is a fine-grained diagnostic analysis, not POS-specific threshold tuning."
            ),
            **pos_analysis,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    if args.run_pos_analysis:
        pos_analysis_output_path = args.pos_analysis_output_path or output_path.with_name(
            f"{output_path.stem}_pos_analysis.csv"
        )
        pos_rows = flatten_pos_analysis_rows(result["pos_analysis"])
        pd.DataFrame(pos_rows).to_csv(pos_analysis_output_path, index=False, encoding="utf-8-sig")
        print(f"Saved POS analysis CSV to: {pos_analysis_output_path}")

    print(f"Saved post-hoc ensemble search to: {output_path}")
    print("All-member mean test F1:", result["all_member_mean"]["test_metrics"]["f1"])
    if result["best_subset_mean"] is not None:
        print("Best subset by validation F1:", result["best_subset_mean"])
    if result["best_weighted"] is not None:
        print("Best weighted by validation F1:", result["best_weighted"])


if __name__ == "__main__":
    main()
