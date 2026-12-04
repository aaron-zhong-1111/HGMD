from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import torch


@dataclass
class THMNConfig:
    experiment_type: str = "full"
    data_dir: str = "data/VUA20"
    output_dir: str = "outputs"
    model_name: str = "roberta-base"
    max_length: int = 128
    window_size: int = 3
    literal_top_k: int = 8
    literal_min_freq: int = 2
    similarity_threshold: float = 0.45
    use_lemma_literal_neighbors: bool = False
    use_target_markers: bool = False
    use_global_sentence_repr: bool = False
    use_contextual_graph_nodes: bool = False
    use_target_pos_features: bool = False
    use_target_dependency_edges: bool = False
    use_phrase_graph_nodes: bool = False
    use_external_metaphor_knowledge: bool = False
    external_knowledge_path: str = "data/knowledge/processed/external_metaphor_knowledge.json"
    knowledge_similarity_threshold: float = 0.45
    knowledge_max_target_domains: int = 2
    knowledge_max_context_domains: int = 4
    knowledge_target_only: bool = False
    knowledge_require_lexical_target_match: bool = False
    knowledge_require_target_anchor: bool = False
    knowledge_allow_embedding_match: bool = True
    knowledge_use_context_links: bool = True
    knowledge_use_domain_edges: bool = True
    use_wordnet_basic_meaning: bool = False
    wordnet_data_dir: str | None = "data/wordnet"
    wordnet_max_target_synsets: int = 1
    use_wordnet_basic_meaning_contrast: bool = True
    wordnet_max_length: int = 48
    wordnet_use_hypernym_nodes: bool = True
    wordnet_max_hypernyms: int = 1
    wordnet_include_examples: bool = False
    max_phrase_size: int = 3
    batch_size: int = 8
    eval_batch_size: int = 16
    num_epochs: int = 5
    learning_rate: float = 2e-5
    graph_learning_rate: float = 1e-3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    dropout: float = 0.2
    graph_hidden_size: int = 256
    graph_num_layers: int = 2
    use_gated_rgcn: bool = False
    rgcn_gate_bias: float = 1.0
    num_relations: int = 3
    use_class_weight: bool = False
    positive_class_weight: float = 1.0
    use_threshold_tuning: bool = False
    decision_threshold: float = 0.5
    threshold_search_min: float = 0.3
    threshold_search_max: float = 0.7
    threshold_search_step: float = 0.02
    use_official_dev_split: bool = True
    validation_ratio: float = 0.1
    validation_split_unit: str = "sentence"
    split_seed: int | None = None
    enable_probability_ensemble: bool = False
    ensemble_target_f1: float = 0.73
    evaluate_test: bool = True
    export_error_analysis: bool = False
    num_workers: int = 0
    max_grad_norm: float = 1.0
    seeds: list[int] = field(default_factory=lambda: [13, 21, 42, 87, 100])
    max_train_samples: int | None = None
    max_test_samples: int | None = None
    log_interval: int = 100
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self) -> None:
        valid_experiments = {"full", "no_network"}
        if self.experiment_type not in valid_experiments:
            raise ValueError(
                f"Unsupported experiment_type={self.experiment_type!r}. "
                f"Expected one of {sorted(valid_experiments)}."
            )
        if not 0.0 < self.decision_threshold < 1.0:
            raise ValueError("decision_threshold must be between 0 and 1.")
        if not 0.0 < self.threshold_search_min < 1.0:
            raise ValueError("threshold_search_min must be between 0 and 1.")
        if not 0.0 < self.threshold_search_max < 1.0:
            raise ValueError("threshold_search_max must be between 0 and 1.")
        if self.threshold_search_min >= self.threshold_search_max:
            raise ValueError("threshold_search_min must be smaller than threshold_search_max.")
        if self.threshold_search_step <= 0.0:
            raise ValueError("threshold_search_step must be positive.")
        if not 0.0 <= self.validation_ratio < 1.0:
            raise ValueError("validation_ratio must be in [0, 1).")
        if self.validation_split_unit not in {"row", "sentence"}:
            raise ValueError("validation_split_unit must be either 'row' or 'sentence'.")
        if self.split_seed is not None and self.split_seed < 0:
            raise ValueError("split_seed must be non-negative when provided.")
        if not 0.0 < self.ensemble_target_f1 <= 1.0:
            raise ValueError("ensemble_target_f1 must be in (0, 1].")
        if self.enable_probability_ensemble and len(self.seeds) < 2:
            raise ValueError("Probability ensembling requires at least two training seeds.")
        if self.enable_probability_ensemble and not self.evaluate_test:
            raise ValueError("Probability ensembling requires evaluate_test=true.")
        if self.max_phrase_size < 2:
            raise ValueError("max_phrase_size must be at least 2.")
        if self.knowledge_similarity_threshold <= 0.0:
            raise ValueError("knowledge_similarity_threshold must be positive.")
        if self.knowledge_max_target_domains < 0:
            raise ValueError("knowledge_max_target_domains must be non-negative.")
        if self.knowledge_max_context_domains < 0:
            raise ValueError("knowledge_max_context_domains must be non-negative.")
        if self.wordnet_max_target_synsets < 0:
            raise ValueError("wordnet_max_target_synsets must be non-negative.")
        if self.wordnet_max_length < 4:
            raise ValueError("wordnet_max_length must be at least 4.")
        if self.wordnet_max_hypernyms < 0:
            raise ValueError("wordnet_max_hypernyms must be non-negative.")
        if self.rgcn_gate_bias < -10.0 or self.rgcn_gate_bias > 10.0:
            raise ValueError("rgcn_gate_bias should be in [-10, 10].")

    @property
    def use_graph_branch(self) -> bool:
        return self.experiment_type == "full"

    @property
    def use_knowledge_nodes(self) -> bool:
        return self.use_external_metaphor_knowledge or (
            self.use_wordnet_basic_meaning and not self.use_wordnet_basic_meaning_contrast
        )

    @property
    def effective_num_relations(self) -> int:
        extra_relations = 0
        if self.use_phrase_graph_nodes:
            extra_relations += 2
        if self.use_target_dependency_edges:
            extra_relations += 1
        if self.use_knowledge_nodes:
            extra_relations += 3
        return self.num_relations + extra_relations

    @property
    def effective_num_node_types(self) -> int:
        base_node_types = 3
        if self.use_phrase_graph_nodes:
            base_node_types += 1
        if self.use_knowledge_nodes:
            base_node_types += 1
        return base_node_types

    @classmethod
    def from_json(cls, path: str | Path) -> "THMNConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        config_fields = {item.name for item in fields(cls)}
        config_data = {key: value for key, value in data.items() if not key.startswith("_")}
        unknown_keys = sorted(set(config_data) - config_fields)
        if unknown_keys:
            raise ValueError(
                f"Unknown config option(s) in {path}: {unknown_keys}. "
                "Use keys starting with '_' for comments or notes."
            )
        return cls(**config_data)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def train_path(self) -> Path:
        return Path(self.data_dir) / "train.tsv"

    @property
    def test_path(self) -> Path:
        return Path(self.data_dir) / "test.tsv"

    @property
    def dev_path(self) -> Path:
        return Path(self.data_dir) / "dev.tsv"

    @property
    def logs_dir(self) -> Path:
        return Path(self.output_dir) / "logs"

    @property
    def checkpoints_dir(self) -> Path:
        return Path(self.output_dir) / "checkpoints"

    @property
    def results_dir(self) -> Path:
        return Path(self.output_dir) / "results"

    def ensure_output_dirs(self) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
