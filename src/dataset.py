from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .graph_builder import TargetGraphBuilder, is_valid_graph_word, lemmatize_word, normalize_word
from .wordnet_knowledge import WordNetBasicMeaningKnowledge


TARGET_START_TOKEN = "<tgt>"
TARGET_END_TOKEN = "</tgt>"


def load_vua_data(path: str, max_samples: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    rename_map = {}
    if "w_index" not in df.columns and "v_index" in df.columns:
        rename_map["v_index"] = "w_index"
    if rename_map:
        df = df.rename(columns=rename_map)

    required_columns = {"index", "label", "sentence", "w_index"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing_columns)}")

    if "POS" not in df.columns:
        df["POS"] = "UNK"
    if "FGPOS" not in df.columns:
        df["FGPOS"] = "UNK"

    if max_samples is not None:
        df = df.iloc[:max_samples].copy()
    df["sentence"] = df["sentence"].fillna("").astype(str)
    df["POS"] = df["POS"].fillna("UNK").astype(str)
    df["FGPOS"] = df["FGPOS"].fillna("UNK").astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    df["w_index"] = pd.to_numeric(df["w_index"], errors="raise").astype(int)
    return df


def build_literal_neighbor_dict(
    train_df: pd.DataFrame,
    window_size: int,
    top_k: int,
    min_freq: int = 2,
    use_lemma: bool = False,
) -> dict[str, list[str]]:
    neighbor_counts: dict[str, Counter] = defaultdict(Counter)

    literal_df = train_df[train_df["label"] == 0]
    for row in literal_df.itertuples(index=False):
        tokens = row.sentence.split()
        if not tokens:
            continue
        target_index = min(max(int(row.w_index), 0), len(tokens) - 1)
        target_word = lemmatize_word(tokens[target_index]) if use_lemma else normalize_word(tokens[target_index])
        if not target_word:
            continue

        left = max(0, target_index - window_size)
        right = min(len(tokens), target_index + window_size + 1)
        for idx in range(left, right):
            if idx == target_index:
                continue
            neighbor = tokens[idx]
            if is_valid_graph_word(neighbor):
                neighbor_key = lemmatize_word(neighbor) if use_lemma else normalize_word(neighbor)
                if neighbor_key:
                    neighbor_counts[target_word][neighbor_key] += 1

    literal_neighbors: dict[str, list[str]] = {}
    for target_word, counts in neighbor_counts.items():
        frequent_neighbors = [word for word, freq in counts.most_common() if freq >= min_freq][:top_k]
        literal_neighbors[target_word] = frequent_neighbors
    return literal_neighbors


def get_word_spans(sentence: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for token in sentence.split():
        start = sentence.find(token, cursor)
        if start < 0:
            start = cursor
        end = start + len(token)
        spans.append((start, end))
        cursor = end
    return spans


def build_target_mask(offset_mapping: list[tuple[int, int]], target_span: tuple[int, int]) -> torch.Tensor:
    target_start, target_end = target_span
    mask = []
    for start, end in offset_mapping:
        if start == end == 0:
            mask.append(0.0)
            continue
        overlaps = max(start, target_start) < min(end, target_end)
        mask.append(1.0 if overlaps else 0.0)
    target_mask = torch.tensor(mask, dtype=torch.float)
    if target_mask.sum() == 0:
        target_mask[0] = 1.0
    return target_mask


def build_span_mask(offset_mapping: list[tuple[int, int]], span: tuple[int, int] | None) -> torch.Tensor:
    if span is None:
        return torch.zeros(len(offset_mapping), dtype=torch.float)

    span_start, span_end = span
    mask = []
    for start, end in offset_mapping:
        if start == end == 0:
            mask.append(0.0)
            continue
        overlaps = max(start, span_start) < min(end, span_end)
        mask.append(1.0 if overlaps else 0.0)
    return torch.tensor(mask, dtype=torch.float)


def crop_encoding_around_target(encoding: dict[str, Any], target_span: tuple[int, int], max_length: int) -> dict[str, Any]:
    if len(encoding["input_ids"]) <= max_length:
        return encoding

    offsets = encoding["offset_mapping"]
    special_mask = encoding["special_tokens_mask"]
    content_positions = [idx for idx, is_special in enumerate(special_mask) if not is_special]
    target_positions = [
        idx
        for idx in content_positions
        if max(offsets[idx][0], target_span[0]) < min(offsets[idx][1], target_span[1])
    ]
    if not target_positions:
        raise ValueError("Target token could not be located before target-centered truncation.")

    prefix_positions = list(range(content_positions[0]))
    suffix_positions = list(range(content_positions[-1] + 1, len(offsets)))
    max_content_length = max_length - len(prefix_positions) - len(suffix_positions)
    if max_content_length <= 0:
        raise ValueError("max_length is too small for tokenizer special tokens.")

    target_content_start = content_positions.index(target_positions[0])
    target_content_end = content_positions.index(target_positions[-1]) + 1
    target_width = target_content_end - target_content_start
    if target_width > max_content_length:
        raise ValueError("Target word pieces exceed the available max_length window.")

    left_budget = (max_content_length - target_width) // 2
    content_start = max(0, target_content_start - left_budget)
    content_end = min(len(content_positions), content_start + max_content_length)
    content_start = max(0, content_end - max_content_length)
    kept_positions = prefix_positions + content_positions[content_start:content_end] + suffix_positions

    cropped = {}
    for key, value in encoding.items():
        if isinstance(value, list) and len(value) == len(offsets):
            cropped[key] = [value[idx] for idx in kept_positions]
        else:
            cropped[key] = value
    return cropped


def encode_marked_sentence(
    tokenizer: Any,
    words: list[str],
    target_index: int,
    max_length: int,
) -> tuple[dict[str, Any], tuple[int, int], list[tuple[int, int]]]:
    marked_words = words[:target_index] + [TARGET_START_TOKEN, words[target_index], TARGET_END_TOKEN] + words[target_index + 1 :]
    marked_sentence = " ".join(marked_words)
    marked_spans = get_word_spans(marked_sentence)
    target_span = marked_spans[target_index + 1]

    original_word_spans = []
    for original_index in range(len(words)):
        marked_index = original_index if original_index < target_index else original_index + 2
        if original_index == target_index:
            marked_index = target_index + 1
        original_word_spans.append(marked_spans[marked_index])

    encoding = tokenizer(
        marked_sentence,
        truncation=False,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        add_special_tokens=True,
    )
    encoding = crop_encoding_around_target(encoding, target_span, max_length)
    target_is_present = any(
        max(start, target_span[0]) < min(end, target_span[1])
        for start, end in encoding["offset_mapping"]
    )
    if not target_is_present:
        raise ValueError("Target-centered encoding removed the target word.")
    marker_ids = {
        tokenizer.convert_tokens_to_ids(TARGET_START_TOKEN),
        tokenizer.convert_tokens_to_ids(TARGET_END_TOKEN),
    }
    if not marker_ids.issubset(set(encoding["input_ids"])):
        raise ValueError("Target-centered encoding removed a target marker.")
    target_mask = build_target_mask(encoding["offset_mapping"], target_span)
    return encoding, target_span, original_word_spans


class VUAMetaphorDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer: Any,
        graph_builder: TargetGraphBuilder,
        max_length: int,
        pos_vocab: dict[str, int],
        fgpos_vocab: dict[str, int],
        wordnet_knowledge: WordNetBasicMeaningKnowledge | None = None,
        wordnet_max_length: int = 48,
        use_target_markers: bool = False,
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.graph_builder = graph_builder
        self.max_length = max_length
        self.pos_vocab = pos_vocab
        self.fgpos_vocab = fgpos_vocab
        self.wordnet_knowledge = wordnet_knowledge
        self.wordnet_max_length = wordnet_max_length
        self.use_target_markers = use_target_markers
        self.empty_wordnet_encoding = self.tokenizer(
            "",
            truncation=True,
            max_length=self.wordnet_max_length,
            add_special_tokens=True,
        )

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.dataframe.iloc[index]
        sentence = row["sentence"]
        label = int(row["label"])
        word_index = int(row["w_index"])
        pos_tag = str(row.get("POS", "UNK"))
        fgpos_tag = str(row.get("FGPOS", "UNK"))

        words = sentence.split()
        safe_word_index = min(max(word_index, 0), len(words) - 1)
        spans = get_word_spans(sentence)
        if self.use_target_markers:
            encoding, target_span, encoded_word_spans = encode_marked_sentence(
                self.tokenizer,
                words,
                safe_word_index,
                self.max_length,
            )
        else:
            target_span = spans[safe_word_index]
            encoded_word_spans = spans
            encoding = self.tokenizer(
                sentence,
                truncation=True,
                max_length=self.max_length,
                return_offsets_mapping=True,
                add_special_tokens=True,
            )

        graph = self.graph_builder.build_graph(sentence, safe_word_index, pos_tag)
        node_context_masks = []
        for node_word_span in graph.node_word_spans:
            if node_word_span is None:
                node_span = None
            else:
                span_start, span_end = node_word_span
                node_span = (encoded_word_spans[span_start][0], encoded_word_spans[span_end - 1][1])
            node_context_masks.append(build_span_mask(encoding["offset_mapping"], node_span))
        node_context_masks_tensor = torch.stack(node_context_masks, dim=0)

        wordnet_text = None
        if self.wordnet_knowledge is not None:
            wordnet_text = self.wordnet_knowledge.build_basic_meaning_text(words[safe_word_index], pos_tag)
        wordnet_available = wordnet_text is not None
        wordnet_encoding = self.tokenizer(
            wordnet_text or "",
            truncation=True,
            max_length=self.wordnet_max_length,
            add_special_tokens=True,
        ) if wordnet_available else self.empty_wordnet_encoding

        return {
            "input_ids": torch.tensor(encoding["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoding["attention_mask"], dtype=torch.long),
            "target_mask": build_target_mask(encoding["offset_mapping"], target_span),
            "label": torch.tensor(label, dtype=torch.long),
            "target_pos_id": torch.tensor(self.pos_vocab.get(pos_tag, self.pos_vocab["UNK"]), dtype=torch.long),
            "target_fgpos_id": torch.tensor(self.fgpos_vocab.get(fgpos_tag, self.fgpos_vocab["UNK"]), dtype=torch.long),
            "graph": graph,
            "node_context_masks": node_context_masks_tensor,
            "wordnet_input_ids": torch.tensor(wordnet_encoding["input_ids"], dtype=torch.long),
            "wordnet_attention_mask": torch.tensor(wordnet_encoding["attention_mask"], dtype=torch.long),
            "wordnet_available": torch.tensor(1.0 if wordnet_available else 0.0, dtype=torch.float),
            "meta": {
                "sentence": sentence,
                "target_word": words[safe_word_index],
                "word_index": safe_word_index,
                "pos": pos_tag,
                "fgpos": fgpos_tag,
                "wordnet_text": wordnet_text,
            },
        }


def collate_batch(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    input_ids = pad_sequence([item["input_ids"] for item in batch], batch_first=True, padding_value=pad_token_id)
    attention_mask = pad_sequence([item["attention_mask"] for item in batch], batch_first=True, padding_value=0)
    target_mask = pad_sequence([item["target_mask"] for item in batch], batch_first=True, padding_value=0.0)
    labels = torch.stack([item["label"] for item in batch])
    target_pos_ids = torch.stack([item["target_pos_id"] for item in batch])
    target_fgpos_ids = torch.stack([item["target_fgpos_id"] for item in batch])
    wordnet_input_ids = pad_sequence(
        [item["wordnet_input_ids"] for item in batch],
        batch_first=True,
        padding_value=pad_token_id,
    )
    wordnet_attention_mask = pad_sequence(
        [item["wordnet_attention_mask"] for item in batch],
        batch_first=True,
        padding_value=0,
    )
    wordnet_available_mask = torch.stack([item["wordnet_available"] for item in batch])

    node_piece_tensors: list[torch.Tensor] = []
    node_type_tensors: list[torch.Tensor] = []
    target_node_indices: list[int] = []
    edge_indices: list[torch.Tensor] = []
    edge_types: list[torch.Tensor] = []
    node_context_mask_tensors: list[torch.Tensor] = []
    node_sample_indices: list[int] = []
    node_offset = 0
    max_seq_len = input_ids.size(1)

    for sample_index, item in enumerate(batch):
        graph = item["graph"]
        node_type_tensors.append(torch.tensor(graph.node_types, dtype=torch.long))
        target_node_indices.append(node_offset + graph.target_node_index)
        for ids in graph.node_input_ids:
            node_piece_tensors.append(torch.tensor(ids, dtype=torch.long))
        padded_context_masks = F.pad(item["node_context_masks"], (0, max_seq_len - item["node_context_masks"].size(1)))
        node_context_mask_tensors.append(padded_context_masks)
        node_sample_indices.extend([sample_index] * len(graph.node_types))
        if graph.edge_index:
            edge_tensor = torch.tensor(graph.edge_index, dtype=torch.long).t().contiguous()
            edge_indices.append(edge_tensor + node_offset)
            edge_types.append(torch.tensor(graph.edge_type, dtype=torch.long))
        node_offset += len(graph.node_types)

    node_input_ids = pad_sequence(node_piece_tensors, batch_first=True, padding_value=pad_token_id)
    node_attention_mask = (node_input_ids != pad_token_id).long()
    node_type_ids = torch.cat(node_type_tensors, dim=0)
    target_node_indices_tensor = torch.tensor(target_node_indices, dtype=torch.long)
    node_context_masks = torch.cat(node_context_mask_tensors, dim=0)
    node_sample_indices_tensor = torch.tensor(node_sample_indices, dtype=torch.long)

    if edge_indices:
        edge_index = torch.cat(edge_indices, dim=1)
        edge_type = torch.cat(edge_types, dim=0)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_type = torch.zeros((0,), dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "target_mask": target_mask,
        "labels": labels,
        "target_pos_ids": target_pos_ids,
        "target_fgpos_ids": target_fgpos_ids,
        "wordnet_input_ids": wordnet_input_ids,
        "wordnet_attention_mask": wordnet_attention_mask,
        "wordnet_available_mask": wordnet_available_mask,
        "node_input_ids": node_input_ids,
        "node_attention_mask": node_attention_mask,
        "node_type_ids": node_type_ids,
        "node_context_masks": node_context_masks,
        "node_sample_indices": node_sample_indices_tensor,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "target_node_indices": target_node_indices_tensor,
        "meta": [item["meta"] for item in batch],
    }
