from __future__ import annotations

import argparse
import copy
from functools import partial

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .config import THMNConfig
from .dataset import (
    TARGET_END_TOKEN,
    TARGET_START_TOKEN,
    VUAMetaphorDataset,
    build_literal_neighbor_dict,
    collate_batch,
    load_vua_data,
)
from .evaluate import evaluate_model, find_best_threshold
from .graph_builder import TargetGraphBuilder
from .knowledge import ExternalMetaphorKnowledge
from .metrics import compute_classification_metrics
from .model import THMNModel
from .utils import get_logger, mean_std, save_json, set_seed
from .wordnet_knowledge import WordNetBasicMeaningKnowledge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train THMN on VUA-style metaphor detection data.")

    def add_bool_flag(name: str) -> None:
        parser.add_argument(f"--{name}", dest=name, action="store_true", default=argparse.SUPPRESS)
        parser.add_argument(f"--no_{name}", dest=name, action="store_false", default=argparse.SUPPRESS)

    parser.add_argument("--config_path", type=str, default="configs/experiment.json")
    parser.add_argument("--data_dir", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--output_dir", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--model_name", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--max_length", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--window_size", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--literal_top_k", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--literal_min_freq", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--similarity_threshold", type=float, default=argparse.SUPPRESS)
    add_bool_flag("use_lemma_literal_neighbors")
    add_bool_flag("use_target_markers")
    add_bool_flag("use_global_sentence_repr")
    add_bool_flag("use_contextual_graph_nodes")
    add_bool_flag("use_target_pos_features")
    add_bool_flag("use_target_dependency_edges")
    add_bool_flag("use_phrase_graph_nodes")
    add_bool_flag("use_external_metaphor_knowledge")
    parser.add_argument("--external_knowledge_path", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--knowledge_similarity_threshold", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--knowledge_max_target_domains", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--knowledge_max_context_domains", type=int, default=argparse.SUPPRESS)
    add_bool_flag("knowledge_target_only")
    add_bool_flag("knowledge_require_lexical_target_match")
    add_bool_flag("knowledge_require_target_anchor")
    add_bool_flag("knowledge_allow_embedding_match")
    add_bool_flag("knowledge_use_context_links")
    add_bool_flag("knowledge_use_domain_edges")
    add_bool_flag("use_wordnet_basic_meaning")
    parser.add_argument("--wordnet_data_dir", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--wordnet_max_target_synsets", type=int, default=argparse.SUPPRESS)
    add_bool_flag("use_wordnet_basic_meaning_contrast")
    parser.add_argument("--wordnet_max_length", type=int, default=argparse.SUPPRESS)
    add_bool_flag("wordnet_use_hypernym_nodes")
    parser.add_argument("--wordnet_max_hypernyms", type=int, default=argparse.SUPPRESS)
    add_bool_flag("wordnet_include_examples")
    parser.add_argument("--max_phrase_size", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--batch_size", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--eval_batch_size", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--num_epochs", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--learning_rate", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--graph_learning_rate", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--weight_decay", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--warmup_ratio", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--dropout", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--graph_hidden_size", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--graph_num_layers", type=int, default=argparse.SUPPRESS)
    add_bool_flag("use_gated_rgcn")
    parser.add_argument("--rgcn_gate_bias", type=float, default=argparse.SUPPRESS)
    add_bool_flag("use_class_weight")
    parser.add_argument("--positive_class_weight", type=float, default=argparse.SUPPRESS)
    add_bool_flag("use_threshold_tuning")
    parser.add_argument("--decision_threshold", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--threshold_search_min", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--threshold_search_max", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--threshold_search_step", type=float, default=argparse.SUPPRESS)
    add_bool_flag("use_official_dev_split")
    parser.add_argument("--validation_ratio", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--validation_split_unit", type=str, choices=["row", "sentence"], default=argparse.SUPPRESS)
    parser.add_argument("--split_seed", type=int, default=argparse.SUPPRESS)
    add_bool_flag("enable_probability_ensemble")
    parser.add_argument("--ensemble_target_f1", type=float, default=argparse.SUPPRESS)
    add_bool_flag("evaluate_test")
    add_bool_flag("export_error_analysis")
    parser.add_argument("--num_workers", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--max_grad_norm", type=float, default=argparse.SUPPRESS)
    parser.add_argument("--max_train_samples", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--max_test_samples", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--log_interval", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--seeds", type=int, nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--experiment_type", type=str, choices=["full", "no_network"], default=argparse.SUPPRESS)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> THMNConfig:
    config_path = getattr(args, "config_path", None)
    config = THMNConfig.from_json(config_path) if config_path else THMNConfig()

    for field_name in THMNConfig.__dataclass_fields__:
        if hasattr(args, field_name):
            setattr(config, field_name, getattr(args, field_name))

    config.__post_init__()
    return config


def build_tag_vocab(*series) -> dict[str, int]:
    values = {"UNK"}
    for s in series:
        values.update(str(item) for item in s.fillna("UNK").tolist())
    return {tag: idx for idx, tag in enumerate(sorted(values))}


def split_train_validation(train_df, seed: int, validation_ratio: float, split_unit: str = "sentence"):
    if validation_ratio <= 0.0:
        return train_df.reset_index(drop=True), None, {"split_unit": split_unit, "group_key": None}

    if split_unit == "row":
        split_kwargs = {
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

        return train_split.reset_index(drop=True), val_split.reset_index(drop=True), {
            "split_unit": "row",
            "group_key": None,
            "train_groups": len(train_split),
            "selection_groups": len(val_split),
        }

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

    train_group_values = set(train_groups[group_key].tolist())
    val_group_values = set(val_groups[group_key].tolist())
    train_split = train_df[train_df[group_key].isin(train_group_values)]
    val_split = train_df[train_df[group_key].isin(val_group_values)]

    return train_split.reset_index(drop=True), val_split.reset_index(drop=True), {
        "split_unit": "sentence",
        "group_key": group_key,
        "train_groups": len(train_group_values),
        "selection_groups": len(val_group_values),
    }


def create_graph_builder(config: THMNConfig, tokenizer, base_text_encoder, literal_neighbor_df):
    literal_neighbors = {}
    external_knowledge = None
    wordnet_knowledge = None
    if config.use_graph_branch:
        literal_neighbors = build_literal_neighbor_dict(
            train_df=literal_neighbor_df,
            window_size=config.window_size,
            top_k=config.literal_top_k,
            min_freq=config.literal_min_freq,
            use_lemma=config.use_lemma_literal_neighbors,
        )
        if config.use_external_metaphor_knowledge:
            external_knowledge = ExternalMetaphorKnowledge(
                knowledge_path=config.external_knowledge_path,
                tokenizer=tokenizer,
                embedding_weight=base_text_encoder.get_input_embeddings().weight.detach().cpu(),
                similarity_threshold=config.knowledge_similarity_threshold,
                max_target_domains=config.knowledge_max_target_domains,
                max_context_domains=config.knowledge_max_context_domains,
                target_only=config.knowledge_target_only,
                require_lexical_target_match=config.knowledge_require_lexical_target_match,
                require_target_anchor=config.knowledge_require_target_anchor,
                allow_embedding_match=config.knowledge_allow_embedding_match,
                use_context_links=config.knowledge_use_context_links,
                use_domain_edges=config.knowledge_use_domain_edges,
            )
        if config.use_wordnet_basic_meaning:
            wordnet_knowledge = WordNetBasicMeaningKnowledge(
                data_dir=config.wordnet_data_dir,
                max_target_synsets=config.wordnet_max_target_synsets,
                use_hypernym_nodes=config.wordnet_use_hypernym_nodes,
                max_hypernyms=config.wordnet_max_hypernyms,
                include_examples=config.wordnet_include_examples,
            )

    graph_builder = TargetGraphBuilder(
        tokenizer=tokenizer,
        literal_neighbors=literal_neighbors,
        embedding_weight=base_text_encoder.get_input_embeddings().weight.detach().cpu(),
        window_size=config.window_size,
        max_literal_neighbors=config.literal_top_k,
        similarity_threshold=config.similarity_threshold,
        use_graph_structure=config.use_graph_branch,
        use_lemma_literal_neighbors=config.use_lemma_literal_neighbors,
        use_target_dependency_edges=config.use_target_dependency_edges,
        use_phrase_graph_nodes=config.use_phrase_graph_nodes,
        max_phrase_size=config.max_phrase_size,
        external_knowledge=external_knowledge,
        wordnet_knowledge=wordnet_knowledge if not config.use_wordnet_basic_meaning_contrast else None,
    )

    return literal_neighbors, graph_builder, external_knowledge, wordnet_knowledge


def create_dataloader(
    dataframe,
    config: THMNConfig,
    tokenizer,
    graph_builder,
    wordnet_knowledge,
    pos_vocab: dict[str, int],
    fgpos_vocab: dict[str, int],
    batch_size: int,
    shuffle: bool,
):
    dataset = VUAMetaphorDataset(
        dataframe,
        tokenizer,
        graph_builder,
        config.max_length,
        pos_vocab,
        fgpos_vocab,
        wordnet_knowledge=wordnet_knowledge if config.use_wordnet_basic_meaning_contrast else None,
        wordnet_max_length=config.wordnet_max_length,
        use_target_markers=config.use_target_markers,
    )
    collate_fn = partial(collate_batch, pad_token_id=tokenizer.pad_token_id)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
    )


def create_model(config: THMNConfig, text_encoder, pos_vocab: dict[str, int], fgpos_vocab: dict[str, int]) -> THMNModel:
    return THMNModel(
        text_encoder=text_encoder,
        hidden_size=text_encoder.config.hidden_size,
        graph_hidden_size=config.graph_hidden_size,
        num_relations=config.effective_num_relations,
        graph_num_layers=config.graph_num_layers,
        dropout=config.dropout,
        use_graph_branch=config.use_graph_branch,
        use_contextual_graph_nodes=config.use_contextual_graph_nodes,
        num_node_types=config.effective_num_node_types,
        num_pos_tags=len(pos_vocab),
        num_fgpos_tags=len(fgpos_vocab),
        use_target_pos_features=config.use_target_pos_features,
        use_wordnet_basic_meaning_contrast=config.use_wordnet_basic_meaning and config.use_wordnet_basic_meaning_contrast,
        use_global_sentence_repr=config.use_global_sentence_repr,
        use_gated_rgcn=config.use_gated_rgcn,
        rgcn_gate_bias=config.rgcn_gate_bias,
    )


def resize_text_encoder_for_tokenizer(text_encoder, tokenizer) -> None:
    current_vocab_size = text_encoder.get_input_embeddings().num_embeddings
    if current_vocab_size == len(tokenizer):
        return
    if current_vocab_size > len(tokenizer):
        raise ValueError("Tokenizer vocabulary is smaller than the text encoder vocabulary.")
    try:
        text_encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    except TypeError:
        text_encoder.resize_token_embeddings(len(tokenizer))


def build_class_weights(config: THMNConfig) -> torch.Tensor | None:
    if not config.use_class_weight:
        return None
    return torch.tensor([1.0, config.positive_class_weight], dtype=torch.float, device=config.device)


def is_better_result(candidate_metrics: dict[str, float], best_metrics: dict[str, float] | None) -> bool:
    if best_metrics is None:
        return True
    if candidate_metrics["f1"] > best_metrics["f1"]:
        return True
    if candidate_metrics["f1"] == best_metrics["f1"] and candidate_metrics["recall"] > best_metrics["recall"]:
        return True
    return False


def clone_state_dict_to_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def prediction_artifact_path(config: THMNConfig, seed: int):
    return config.results_dir / f"predictions_seed{seed}.npz"


def save_prediction_artifact(
    config: THMNConfig,
    seed: int,
    selection_split_name: str,
    selection_output: dict,
    test_output: dict,
) -> None:
    np.savez_compressed(
        prediction_artifact_path(config, seed),
        selection_split=np.asarray(selection_split_name),
        selection_labels=np.asarray(selection_output["labels"], dtype=np.int8),
        selection_probs=np.asarray(selection_output["positive_probs"], dtype=np.float32),
        test_labels=np.asarray(test_output["labels"], dtype=np.int8),
        test_probs=np.asarray(test_output["positive_probs"], dtype=np.float32),
    )


def public_error_analysis(error_analysis: dict | None) -> dict:
    if error_analysis is None:
        return {}
    return {
        key: value
        for key, value in error_analysis.items()
        if key not in {"labels", "positive_probs"}
    }


def build_probability_ensemble(config: THMNConfig, seeds: list[int]) -> dict:
    selection_labels: np.ndarray | None = None
    test_labels: np.ndarray | None = None
    selection_probabilities: list[np.ndarray] = []
    test_probabilities: list[np.ndarray] = []
    selection_split_name: str | None = None

    for seed in seeds:
        artifact_path = prediction_artifact_path(config, seed)
        if not artifact_path.exists():
            raise FileNotFoundError(f"Missing prediction artifact for seed {seed}: {artifact_path}")

        with np.load(artifact_path, allow_pickle=False) as artifact:
            seed_selection_split = str(artifact["selection_split"].item())
            seed_selection_labels = artifact["selection_labels"].astype(np.int64)
            seed_test_labels = artifact["test_labels"].astype(np.int64)
            seed_selection_probs = artifact["selection_probs"].astype(np.float64)
            seed_test_probs = artifact["test_probs"].astype(np.float64)

        if seed_selection_split == "test":
            raise ValueError("Refusing to tune an ensemble threshold on the test split.")
        if selection_split_name is None:
            selection_split_name = seed_selection_split
        elif seed_selection_split != selection_split_name:
            raise ValueError("All ensemble members must use the same selection split type.")

        if selection_labels is None:
            selection_labels = seed_selection_labels
            test_labels = seed_test_labels
        else:
            if not np.array_equal(selection_labels, seed_selection_labels):
                raise ValueError(
                    "Selection labels differ across seeds. Set split_seed to a fixed value before ensembling."
                )
            if not np.array_equal(test_labels, seed_test_labels):
                raise ValueError("Test labels differ across ensemble members.")

        selection_probabilities.append(seed_selection_probs)
        test_probabilities.append(seed_test_probs)

    assert selection_labels is not None
    assert test_labels is not None
    assert selection_split_name is not None

    ensemble_selection_probs = np.mean(np.stack(selection_probabilities, axis=0), axis=0)
    ensemble_test_probs = np.mean(np.stack(test_probabilities, axis=0), axis=0)
    best_threshold, selection_metrics, _ = find_best_threshold(
        labels=selection_labels.tolist(),
        positive_probs=ensemble_selection_probs.tolist(),
        search_min=config.threshold_search_min,
        search_max=config.threshold_search_max,
        search_step=config.threshold_search_step,
    )
    test_predictions = (ensemble_test_probs >= best_threshold).astype(np.int64)
    test_metrics = compute_classification_metrics(test_labels.tolist(), test_predictions.tolist())
    test_metrics["decision_threshold"] = best_threshold

    ensemble_result = {
        "method": "mean_positive_probability",
        "seeds": seeds,
        "split_seed": config.split_seed,
        "selection_split": selection_split_name,
        "selection_metrics": {**selection_metrics, "decision_threshold": best_threshold},
        "test_metrics": test_metrics,
        "target_f1": config.ensemble_target_f1,
        "reached_target_f1": test_metrics["f1"] >= config.ensemble_target_f1,
    }
    np.savez_compressed(
        config.results_dir / "ensemble_predictions.npz",
        seeds=np.asarray(seeds, dtype=np.int64),
        selection_labels=selection_labels.astype(np.int8),
        selection_probs=ensemble_selection_probs.astype(np.float32),
        test_labels=test_labels.astype(np.int8),
        test_probs=ensemble_test_probs.astype(np.float32),
        decision_threshold=np.asarray(best_threshold, dtype=np.float32),
    )
    save_json(ensemble_result, config.results_dir / "ensemble_summary.json")
    return ensemble_result


def train_one_seed(
    seed: int,
    config: THMNConfig,
    tokenizer,
    base_text_encoder,
    train_df,
    selection_df,
    test_df,
    selection_split_name: str,
    pos_vocab: dict[str, int],
    fgpos_vocab: dict[str, int],
    logger,
) -> dict[str, float]:
    set_seed(seed)
    literal_neighbors, graph_builder, external_knowledge, wordnet_knowledge = create_graph_builder(
        config,
        tokenizer,
        base_text_encoder,
        train_df,
    )
    train_loader = create_dataloader(
        train_df,
        config,
        tokenizer,
        graph_builder,
        wordnet_knowledge,
        pos_vocab,
        fgpos_vocab,
        batch_size=config.batch_size,
        shuffle=True,
    )
    selection_loader = create_dataloader(
        selection_df,
        config,
        tokenizer,
        graph_builder,
        wordnet_knowledge,
        pos_vocab,
        fgpos_vocab,
        batch_size=config.eval_batch_size,
        shuffle=False,
    )
    test_loader = None
    if config.evaluate_test or selection_split_name == "test":
        test_loader = create_dataloader(
            test_df,
            config,
            tokenizer,
            graph_builder,
            wordnet_knowledge,
            pos_vocab,
            fgpos_vocab,
            batch_size=config.eval_batch_size,
            shuffle=False,
        )

    logger.info(
        "seed=%s selection_split=%s train_size=%s selection_size=%s test_size=%s literal_neighbor_targets=%s",
        seed,
        selection_split_name,
        len(train_df),
        len(selection_df),
        len(test_df),
        len(literal_neighbors),
    )
    if external_knowledge is not None:
        logger.info(
            "seed=%s external_knowledge domains=%s edges=%s threshold=%.2f max_target_domains=%s max_context_domains=%s",
            seed,
            len(external_knowledge.domains),
            len(external_knowledge.edges),
            config.knowledge_similarity_threshold,
            config.knowledge_max_target_domains,
            config.knowledge_max_context_domains,
        )
        logger.info(
            "seed=%s external_knowledge target_only=%s require_lexical_target_match=%s require_target_anchor=%s allow_embedding_match=%s use_context_links=%s use_domain_edges=%s",
            seed,
            config.knowledge_target_only,
            config.knowledge_require_lexical_target_match,
            config.knowledge_require_target_anchor,
            config.knowledge_allow_embedding_match,
            config.knowledge_use_context_links,
            config.knowledge_use_domain_edges,
        )
    if wordnet_knowledge is not None:
        logger.info(
            "seed=%s wordnet_basic_meaning data_dir=%s max_target_synsets=%s use_contrast=%s wordnet_max_length=%s use_hypernym_nodes=%s max_hypernyms=%s include_examples=%s",
            seed,
            wordnet_knowledge.data_dir,
            config.wordnet_max_target_synsets,
            config.use_wordnet_basic_meaning_contrast,
            config.wordnet_max_length,
            config.wordnet_use_hypernym_nodes,
            config.wordnet_max_hypernyms,
            config.wordnet_include_examples,
        )

    seed_text_encoder = copy.deepcopy(base_text_encoder)
    resize_text_encoder_for_tokenizer(seed_text_encoder, tokenizer)
    model = create_model(config, seed_text_encoder, pos_vocab, fgpos_vocab).to(config.device)
    class_weights = build_class_weights(config)

    graph_param_ids = {id(param) for param in model.classifier.parameters()}
    graph_and_head_params = list(model.classifier.parameters())
    if model.graph_encoder is not None:
        graph_param_ids.update(id(param) for param in model.graph_encoder.parameters())
        graph_and_head_params = list(model.graph_encoder.parameters()) + graph_and_head_params
    if model.wordnet_contrast_projection is not None:
        graph_param_ids.update(id(param) for param in model.wordnet_contrast_projection.parameters())
        graph_and_head_params = list(model.wordnet_contrast_projection.parameters()) + graph_and_head_params
    if model.global_context_projection is not None:
        graph_param_ids.update(id(param) for param in model.global_context_projection.parameters())
        graph_and_head_params = list(model.global_context_projection.parameters()) + graph_and_head_params

    text_params = [param for param in model.parameters() if id(param) not in graph_param_ids]

    optimizer = AdamW(
        [
            {"params": text_params, "lr": config.learning_rate},
            {"params": graph_and_head_params, "lr": config.graph_learning_rate},
        ],
        weight_decay=config.weight_decay,
    )

    total_steps = len(train_loader) * config.num_epochs
    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_epoch: int | None = None
    best_selection_metrics: dict[str, float] | None = None
    best_selection_error_analysis = None
    best_model_state = None

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        running_loss = 0.0

        progress_bar = tqdm(train_loader, desc=f"Seed {seed} Epoch {epoch}")
        for step, batch in enumerate(progress_bar, start=1):
            batch = {
                key: value.to(config.device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            optimizer.zero_grad()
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
            loss = outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            if step % config.log_interval == 0:
                avg_loss = running_loss / step
                progress_bar.set_postfix(loss=f"{avg_loss:.4f}")

        selection_metrics, selection_error_analysis = evaluate_model(
            model,
            selection_loader,
            config.device,
            class_weights=class_weights,
            decision_threshold=config.decision_threshold,
            use_threshold_tuning=config.use_threshold_tuning,
            threshold_search_min=config.threshold_search_min,
            threshold_search_max=config.threshold_search_max,
            threshold_search_step=config.threshold_search_step,
            return_predictions=True,
        )
        logger.info(
            "seed=%s epoch=%s train_loss=%.4f %s_loss=%.4f threshold=%.2f acc=%.4f prec=%.4f rec=%.4f f1=%.4f",
            seed,
            epoch,
            running_loss / max(len(train_loader), 1),
            selection_split_name,
            selection_metrics["loss"],
            selection_metrics["decision_threshold"],
            selection_metrics["accuracy"],
            selection_metrics["precision"],
            selection_metrics["recall"],
            selection_metrics["f1"],
        )

        if is_better_result(selection_metrics, best_selection_metrics):
            best_epoch = epoch
            best_selection_metrics = dict(selection_metrics)
            best_selection_error_analysis = selection_error_analysis
            best_model_state = clone_state_dict_to_cpu(model)

    assert best_epoch is not None
    assert best_selection_metrics is not None
    assert best_model_state is not None

    model.load_state_dict(best_model_state)
    model.to(config.device)

    test_metrics = None
    test_error_analysis = None
    if selection_split_name != "test" and config.evaluate_test:
        assert test_loader is not None
        test_metrics, test_error_analysis = evaluate_model(
            model,
            test_loader,
            config.device,
            class_weights=class_weights,
            decision_threshold=best_selection_metrics["decision_threshold"],
            use_threshold_tuning=False,
            threshold_search_min=config.threshold_search_min,
            threshold_search_max=config.threshold_search_max,
            threshold_search_step=config.threshold_search_step,
            return_predictions=True,
        )
    elif selection_split_name == "test":
        test_metrics = dict(best_selection_metrics)
        test_error_analysis = best_selection_error_analysis

    assert best_selection_error_analysis is not None
    if test_metrics is not None and test_error_analysis is not None:
        save_prediction_artifact(
            config=config,
            seed=seed,
            selection_split_name=selection_split_name,
            selection_output=best_selection_error_analysis,
            test_output=test_error_analysis,
        )
        logger.info(
            "seed=%s best_epoch=%s selection_split=%s selection_f1=%.4f test_loss=%.4f test_threshold=%.2f test_acc=%.4f test_prec=%.4f test_rec=%.4f test_f1=%.4f",
            seed,
            best_epoch,
            selection_split_name,
            best_selection_metrics["f1"],
            test_metrics["loss"],
            test_metrics["decision_threshold"],
            test_metrics["accuracy"],
            test_metrics["precision"],
            test_metrics["recall"],
            test_metrics["f1"],
        )
    else:
        logger.info(
            "seed=%s best_epoch=%s selection_split=%s selection_f1=%.4f test_evaluation=skipped",
            seed,
            best_epoch,
            selection_split_name,
            best_selection_metrics["f1"],
        )

    checkpoint_path = config.checkpoints_dir / f"thmn_seed{seed}.pt"
    torch.save(
        {
            "seed": seed,
            "epoch": best_epoch,
            "config": config.to_dict(),
            "model_state_dict": best_model_state,
            "selection_split": selection_split_name,
            "selection_metrics": best_selection_metrics,
            "test_metrics": test_metrics,
        },
        checkpoint_path,
    )

    if config.export_error_analysis and test_metrics is not None and test_error_analysis is not None:
        error_analysis_path = config.results_dir / f"error_analysis_seed{seed}_epoch{best_epoch}_test.json"
        save_json(
            {
                "seed": seed,
                "epoch": best_epoch,
                "experiment_type": config.experiment_type,
                "selection_split": selection_split_name,
                "selection_metrics": best_selection_metrics,
                "metrics": test_metrics,
                **public_error_analysis(test_error_analysis),
            },
            error_analysis_path,
        )

    result = {
        "epoch": best_epoch,
        "selection_split": selection_split_name,
        "selection_metrics": best_selection_metrics,
    }
    if test_metrics is not None:
        result.update(test_metrics)
    return result


def main() -> None:
    args = parse_args()
    config = build_config(args)
    config.ensure_output_dirs()

    train_df = load_vua_data(str(config.train_path), max_samples=config.max_train_samples)
    test_df = load_vua_data(str(config.test_path), max_samples=config.max_test_samples)
    dev_df = None
    if config.use_official_dev_split and config.dev_path.exists():
        dev_df = load_vua_data(str(config.dev_path))

    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if config.use_target_markers:
        tokenizer.add_special_tokens(
            {"additional_special_tokens": [TARGET_START_TOKEN, TARGET_END_TOKEN]}
        )

    base_text_encoder = AutoModel.from_pretrained(config.model_name, add_pooling_layer=False)
    pos_vocab = build_tag_vocab(train_df["POS"])
    fgpos_vocab = build_tag_vocab(train_df["FGPOS"])

    experiment_logger = get_logger(config.logs_dir / "train.log")
    experiment_logger.info(
        "experiment_type=%s train_size=%s dev_size=%s test_size=%s validation_ratio=%.2f validation_split_unit=%s use_official_dev_split=%s",
        config.experiment_type,
        len(train_df),
        len(dev_df) if dev_df is not None else 0,
        len(test_df),
        config.validation_ratio,
        config.validation_split_unit,
        dev_df is not None,
    )
    if config.use_official_dev_split and dev_df is None:
        experiment_logger.info("official dev split not found at %s; falling back to validation split", config.dev_path)
    if dev_df is not None and config.validation_ratio > 0.0:
        experiment_logger.info(
            "official dev split detected at %s; validation_ratio=%.2f will be ignored",
            config.dev_path,
            config.validation_ratio,
        )
    fixed_train_df = None
    fixed_selection_df = None
    fixed_split_info = None
    if dev_df is None and config.split_seed is not None:
        fixed_train_df, fixed_selection_df, fixed_split_info = split_train_validation(
            train_df,
            config.split_seed,
            config.validation_ratio,
            config.validation_split_unit,
        )
        if fixed_selection_df is None and config.enable_probability_ensemble:
            raise ValueError("Probability ensembling requires a validation or dev split.")
        if fixed_selection_df is not None:
            group_key = fixed_split_info["group_key"]
            selection_group_ids = (
                sorted(str(value) for value in fixed_selection_df[group_key].unique().tolist())
                if group_key is not None
                else []
            )
            split_manifest = {
                "split_seed": config.split_seed,
                "validation_ratio": config.validation_ratio,
                "validation_split_unit": fixed_split_info["split_unit"],
                "group_key": group_key,
                "train_rows": len(fixed_train_df),
                "selection_rows": len(fixed_selection_df),
                "train_groups": fixed_split_info.get("train_groups"),
                "selection_groups": fixed_split_info.get("selection_groups"),
                "selection_positive_count": int(fixed_selection_df["label"].sum()),
                "selection_positive_rate": float(fixed_selection_df["label"].mean()),
                "selection_group_ids": selection_group_ids,
            }
            save_json(split_manifest, config.results_dir / "validation_split_manifest.json")
            experiment_logger.info(
                "fixed validation split_seed=%s split_unit=%s group_key=%s train_rows=%s selection_rows=%s train_groups=%s selection_groups=%s",
                config.split_seed,
                fixed_split_info["split_unit"],
                group_key,
                len(fixed_train_df),
                len(fixed_selection_df),
                fixed_split_info.get("train_groups"),
                fixed_split_info.get("selection_groups"),
            )
    experiment_logger.info(
        "device=%s model=%s train_seeds=%s split_seed=%s probability_ensemble=%s ensemble_target_f1=%.4f evaluate_test=%s use_target_markers=%s use_global_sentence_repr=%s use_graph_branch=%s use_gated_rgcn=%s rgcn_gate_bias=%.2f use_contextual_graph_nodes=%s use_target_pos_features=%s use_target_dependency_edges=%s use_phrase_graph_nodes=%s use_external_metaphor_knowledge=%s knowledge_target_only=%s knowledge_require_lexical_target_match=%s knowledge_require_target_anchor=%s knowledge_allow_embedding_match=%s knowledge_use_context_links=%s knowledge_use_domain_edges=%s use_wordnet_basic_meaning=%s use_wordnet_basic_meaning_contrast=%s wordnet_max_target_synsets=%s wordnet_max_length=%s wordnet_use_hypernym_nodes=%s wordnet_max_hypernyms=%s wordnet_include_examples=%s use_lemma_literal_neighbors=%s use_class_weight=%s positive_class_weight=%s use_threshold_tuning=%s decision_threshold=%.2f search_range=[%.2f, %.2f] step=%.2f export_error_analysis=%s",
        config.device,
        config.model_name,
        config.seeds,
        config.split_seed,
        config.enable_probability_ensemble,
        config.ensemble_target_f1,
        config.evaluate_test,
        config.use_target_markers,
        config.use_global_sentence_repr,
        config.use_graph_branch,
        config.use_gated_rgcn,
        config.rgcn_gate_bias,
        config.use_contextual_graph_nodes,
        config.use_target_pos_features,
        config.use_target_dependency_edges,
        config.use_phrase_graph_nodes,
        config.use_external_metaphor_knowledge,
        config.knowledge_target_only,
        config.knowledge_require_lexical_target_match,
        config.knowledge_require_target_anchor,
        config.knowledge_allow_embedding_match,
        config.knowledge_use_context_links,
        config.knowledge_use_domain_edges,
        config.use_wordnet_basic_meaning,
        config.use_wordnet_basic_meaning_contrast,
        config.wordnet_max_target_synsets,
        config.wordnet_max_length,
        config.wordnet_use_hypernym_nodes,
        config.wordnet_max_hypernyms,
        config.wordnet_include_examples,
        config.use_lemma_literal_neighbors,
        config.use_class_weight,
        config.positive_class_weight,
        config.use_threshold_tuning,
        config.decision_threshold,
        config.threshold_search_min,
        config.threshold_search_max,
        config.threshold_search_step,
        config.export_error_analysis,
    )

    seed_results = []
    for seed in config.seeds:
        seed_logger = get_logger(config.logs_dir / f"seed_{seed}.log")
        seed_logger.info("starting train_seed=%s split_seed=%s", seed, config.split_seed)
        if dev_df is not None:
            seed_train_df = train_df
            selection_df = dev_df
            selection_split_name = "dev"
        elif fixed_train_df is not None:
            seed_train_df = fixed_train_df
            selection_df = fixed_selection_df if fixed_selection_df is not None else test_df
            selection_split_name = "validation" if fixed_selection_df is not None else "test"
            if fixed_selection_df is not None:
                assert fixed_split_info is not None
                seed_logger.info(
                    "train_seed=%s fixed_split_seed=%s validation_split_unit=%s group_key=%s train_groups=%s selection_groups=%s",
                    seed,
                    config.split_seed,
                    fixed_split_info["split_unit"],
                    fixed_split_info["group_key"],
                    fixed_split_info["train_groups"],
                    fixed_split_info["selection_groups"],
                )
        else:
            seed_train_df, val_df, split_info = split_train_validation(
                train_df,
                seed,
                config.validation_ratio,
                config.validation_split_unit,
            )
            selection_df = val_df if val_df is not None else test_df
            selection_split_name = "validation" if val_df is not None else "test"
            if val_df is not None:
                seed_logger.info(
                    "seed=%s validation_split_unit=%s group_key=%s train_groups=%s selection_groups=%s",
                    seed,
                    split_info["split_unit"],
                    split_info["group_key"],
                    split_info["train_groups"],
                    split_info["selection_groups"],
                )
        best_metrics = train_one_seed(
            seed=seed,
            config=config,
            tokenizer=tokenizer,
            base_text_encoder=base_text_encoder,
            train_df=seed_train_df,
            selection_df=selection_df,
            test_df=test_df,
            selection_split_name=selection_split_name,
            pos_vocab=pos_vocab,
            fgpos_vocab=fgpos_vocab,
            logger=seed_logger,
        )
        seed_logger.info("best seed result: %s", best_metrics)
        save_json({"seed": seed, **best_metrics}, config.results_dir / f"seed_{seed}.json")
        seed_results.append({"seed": seed, **best_metrics})

    ensemble_result = None
    if config.enable_probability_ensemble:
        ensemble_result = build_probability_ensemble(config, config.seeds)
        experiment_logger.info("probability_ensemble=%s", ensemble_result)

    summary = {
        "config": config.to_dict(),
        "seed_results": seed_results,
        "selection_accuracy": mean_std([item["selection_metrics"]["accuracy"] for item in seed_results]),
        "selection_precision": mean_std([item["selection_metrics"]["precision"] for item in seed_results]),
        "selection_recall": mean_std([item["selection_metrics"]["recall"] for item in seed_results]),
        "selection_f1": mean_std([item["selection_metrics"]["f1"] for item in seed_results]),
    }
    if all("f1" in item for item in seed_results):
        summary.update(
            {
                "accuracy": mean_std([item["accuracy"] for item in seed_results]),
                "precision": mean_std([item["precision"] for item in seed_results]),
                "recall": mean_std([item["recall"] for item in seed_results]),
                "f1": mean_std([item["f1"] for item in seed_results]),
            }
        )
    if ensemble_result is not None:
        summary["ensemble"] = ensemble_result
    save_json(summary, config.results_dir / "summary.json")
    experiment_logger.info("summary=%s", summary)

    print("Training complete. Summary saved to:", config.results_dir / "summary.json")
    if ensemble_result is not None:
        print("Ensemble summary saved to:", config.results_dir / "ensemble_summary.json")


if __name__ == "__main__":
    main()
