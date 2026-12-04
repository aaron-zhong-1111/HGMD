from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .knowledge import ExternalMetaphorKnowledge, SampleKnowledge
from .wordnet_knowledge import WordNetBasicMeaningKnowledge


PUNCT_RE = re.compile(r"^[^\w]+$|^_+$")
CLAUSE_BREAK_RE = re.compile(r"^[,;:.!?]+$")

FUNCTION_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this", "these", "those",
    "to", "of", "for", "with", "in", "on", "at", "by", "from", "into", "onto", "over", "under",
    "up", "down", "out", "off", "through", "across", "about", "after", "before", "between", "during",
    "without", "within", "as", "is", "am", "are", "was", "were", "be", "been", "being", "do", "does",
    "did", "have", "has", "had", "having", "will", "would", "shall", "should", "can", "could", "may",
    "might", "must", "it", "its", "they", "them", "their", "he", "him", "his", "she", "her", "hers",
    "we", "us", "our", "you", "your", "i", "me", "my", "mine", "who", "whom", "which", "what", "when",
    "where", "why", "how", "not", "no", "nor", "so", "too", "very", "just", "also", "only", "all",
}

IRREGULAR_LEMMAS = {
    "am": "be",
    "are": "be",
    "is": "be",
    "was": "be",
    "were": "be",
    "been": "be",
    "being": "be",
    "has": "have",
    "had": "have",
    "having": "have",
    "does": "do",
    "did": "do",
    "done": "do",
    "doing": "do",
    "goes": "go",
    "went": "go",
    "gone": "go",
    "gets": "get",
    "got": "get",
    "getting": "get",
    "comes": "come",
    "came": "come",
    "coming": "come",
    "runs": "run",
    "ran": "run",
    "running": "run",
    "makes": "make",
    "made": "make",
    "making": "make",
    "takes": "take",
    "took": "take",
    "taken": "take",
    "taking": "take",
    "gives": "give",
    "gave": "give",
    "given": "give",
    "giving": "give",
    "keeps": "keep",
    "kept": "keep",
    "keeping": "keep",
    "holds": "hold",
    "held": "hold",
    "holding": "hold",
    "feels": "feel",
    "felt": "feel",
    "feeling": "feel",
    "leaves": "leave",
    "left": "leave",
    "leaving": "leave",
    "says": "say",
    "said": "say",
    "saying": "say",
    "brings": "bring",
    "brought": "bring",
    "bringing": "bring",
    "finds": "find",
    "found": "find",
    "finding": "find",
    "thinks": "think",
    "thought": "think",
    "thinking": "think",
    "buys": "buy",
    "bought": "buy",
    "buying": "buy",
    "knows": "know",
    "knew": "know",
    "known": "know",
    "knowing": "know",
    "stands": "stand",
    "stood": "stand",
    "standing": "stand",
    "grows": "grow",
    "grew": "grow",
    "grown": "grow",
    "growing": "grow",
    "becomes": "become",
    "became": "become",
    "becoming": "become",
    "children": "child",
    "men": "man",
    "women": "woman",
    "people": "person",
    "mice": "mouse",
    "teeth": "tooth",
    "feet": "foot",
}


def normalize_word(word: str) -> str:
    return re.sub(r"(^[^\w]+|[^\w]+$)", "", word.lower())


def lemmatize_word(word: str) -> str:
    normalized = normalize_word(word)
    if not normalized:
        return ""

    if normalized in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[normalized]

    if len(normalized) > 4 and normalized.endswith("ies"):
        return normalized[:-3] + "y"

    if len(normalized) > 5 and normalized.endswith("ing"):
        stem = normalized[:-3]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        if stem.endswith(("at", "iz")):
            return stem + "e"
        return stem

    if len(normalized) > 4 and normalized.endswith("ied"):
        return normalized[:-3] + "y"

    if len(normalized) > 3 and normalized.endswith("ed"):
        stem = normalized[:-2]
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            stem = stem[:-1]
        if stem.endswith(("at", "iz")) or normalized.endswith(("ted", "ded", "ned", "red", "zed", "sed", "ved")):
            return stem + "e"
        return stem

    if len(normalized) > 3 and normalized.endswith("es") and not normalized.endswith(("ses", "xes", "zes")):
        return normalized[:-1]

    if len(normalized) > 3 and normalized.endswith("s") and not normalized.endswith("ss"):
        return normalized[:-1]

    return normalized


def is_valid_graph_word(word: str) -> bool:
    normalized = normalize_word(word)
    return bool(normalized) and not PUNCT_RE.match(word)


@dataclass
class GraphSample:
    node_words: list[str]
    node_types: list[int]
    node_word_indices: list[int]
    node_word_spans: list[tuple[int, int] | None]
    node_input_ids: list[list[int]]
    edge_index: list[list[int]]
    edge_type: list[int]
    target_node_index: int = 0


def merge_sample_knowledge(knowledge_items: list[SampleKnowledge | None]) -> SampleKnowledge | None:
    ordered_candidates = []
    seen_domain_ids: set[str] = set()
    target_domain_ids: list[str] = []
    context_links: list[tuple[int, str]] = []
    seen_context_links: set[tuple[int, str]] = set()
    domain_edges: set[tuple[str, str]] = set()

    for item in knowledge_items:
        if item is None:
            continue
        for candidate in item.domain_candidates:
            if candidate.domain_id not in seen_domain_ids:
                ordered_candidates.append(candidate)
                seen_domain_ids.add(candidate.domain_id)
        for domain_id in item.target_domain_ids:
            if domain_id in seen_domain_ids and domain_id not in target_domain_ids:
                target_domain_ids.append(domain_id)
        for context_link in item.context_links:
            if context_link not in seen_context_links:
                context_links.append(context_link)
                seen_context_links.add(context_link)
        domain_edges.update(item.domain_edges)

    if not ordered_candidates and not target_domain_ids and not context_links and not domain_edges:
        return None

    return SampleKnowledge(
        domain_candidates=ordered_candidates,
        target_domain_ids=target_domain_ids,
        context_links=context_links,
        domain_edges=sorted(domain_edges),
    )


class TargetGraphBuilder:
    def __init__(
        self,
        tokenizer: Any,
        literal_neighbors: dict[str, list[str]],
        embedding_weight: torch.Tensor,
        window_size: int = 3,
        max_literal_neighbors: int = 8,
        similarity_threshold: float = 0.45,
        use_graph_structure: bool = True,
        use_lemma_literal_neighbors: bool = False,
        use_target_dependency_edges: bool = False,
        use_phrase_graph_nodes: bool = False,
        max_phrase_size: int = 3,
        external_knowledge: ExternalMetaphorKnowledge | None = None,
        wordnet_knowledge: WordNetBasicMeaningKnowledge | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.literal_neighbors = literal_neighbors
        self.embedding_weight = embedding_weight.cpu()
        self.window_size = window_size
        self.max_literal_neighbors = max_literal_neighbors
        self.similarity_threshold = similarity_threshold
        self.use_graph_structure = use_graph_structure
        self.use_lemma_literal_neighbors = use_lemma_literal_neighbors
        self.use_target_dependency_edges = use_target_dependency_edges
        self.use_phrase_graph_nodes = use_phrase_graph_nodes
        self.max_phrase_size = max_phrase_size
        self.external_knowledge = external_knowledge
        self.wordnet_knowledge = wordnet_knowledge
        self.word_embedding_cache: dict[str, torch.Tensor] = {}
        self.wordpiece_cache: dict[str, list[int]] = {}

        self.target_node_type_id = 0
        self.context_node_type_id = 1
        self.literal_node_type_id = 2

        next_node_type_id = 3
        self.phrase_node_type_id: int | None = None
        if self.use_phrase_graph_nodes:
            self.phrase_node_type_id = next_node_type_id
            next_node_type_id += 1

        self.knowledge_node_type_id: int | None = None
        if self.external_knowledge is not None or self.wordnet_knowledge is not None:
            self.knowledge_node_type_id = next_node_type_id

        self.target_context_relation_id = 0
        self.target_literal_relation_id = 1
        self.context_literal_relation_id = 2

        next_relation_id = 3
        self.target_phrase_relation_id: int | None = None
        self.phrase_context_relation_id: int | None = None
        if self.use_phrase_graph_nodes:
            self.target_phrase_relation_id = next_relation_id
            self.phrase_context_relation_id = next_relation_id + 1
            next_relation_id += 2

        self.target_dependency_relation_id: int | None = None
        if self.use_target_dependency_edges:
            self.target_dependency_relation_id = next_relation_id
            next_relation_id += 1

        self.target_knowledge_relation_id: int | None = None
        self.context_knowledge_relation_id: int | None = None
        self.knowledge_knowledge_relation_id: int | None = None
        if self.external_knowledge is not None or self.wordnet_knowledge is not None:
            self.target_knowledge_relation_id = next_relation_id
            self.context_knowledge_relation_id = next_relation_id + 1
            self.knowledge_knowledge_relation_id = next_relation_id + 2

    def tokenize_word(self, word: str) -> list[int]:
        normalized = normalize_word(word) or word.lower()
        if normalized not in self.wordpiece_cache:
            ids = self.tokenizer.encode(normalized, add_special_tokens=False)
            if not ids:
                ids = [self.tokenizer.unk_token_id]
            self.wordpiece_cache[normalized] = ids
        return self.wordpiece_cache[normalized]

    def get_word_embedding(self, word: str) -> torch.Tensor:
        normalized = normalize_word(word) or word.lower()
        if normalized not in self.word_embedding_cache:
            ids = self.tokenize_word(normalized)
            ids_tensor = torch.tensor(ids, dtype=torch.long)
            vector = self.embedding_weight[ids_tensor].mean(dim=0)
            self.word_embedding_cache[normalized] = F.normalize(vector, dim=0)
        return self.word_embedding_cache[normalized]

    def extract_context_words(self, tokens: list[str], target_index: int) -> list[tuple[int, str]]:
        context_words: list[tuple[int, str]] = []
        left = max(0, target_index - self.window_size)
        right = min(len(tokens), target_index + self.window_size + 1)
        for idx in range(left, right):
            if idx == target_index:
                continue
            word = tokens[idx]
            if is_valid_graph_word(word):
                context_words.append((idx, word))
        return context_words

    def extract_target_dependency_indices(
        self,
        tokens: list[str],
        target_index: int,
        context_indices: list[int],
    ) -> list[int]:
        if not self.use_target_dependency_edges:
            return []

        context_index_set = set(context_indices)
        if not context_index_set:
            return []

        left_boundary = 0
        for idx in range(target_index - 1, -1, -1):
            if CLAUSE_BREAK_RE.match(tokens[idx]):
                left_boundary = idx + 1
                break

        right_boundary = len(tokens) - 1
        for idx in range(target_index + 1, len(tokens)):
            if CLAUSE_BREAK_RE.match(tokens[idx]):
                right_boundary = idx - 1
                break

        dependency_indices: list[int] = []

        def is_content_word(token: str) -> bool:
            normalized = normalize_word(token)
            return bool(normalized) and normalized not in FUNCTION_WORDS

        for direction in (-1, 1):
            idx = target_index + direction
            while left_boundary <= idx <= right_boundary:
                if idx in context_index_set and is_content_word(tokens[idx]):
                    dependency_indices.append(idx)
                    break
                idx += direction

        for idx in range(max(left_boundary, target_index - 2), min(right_boundary, target_index + 2) + 1):
            if idx == target_index:
                continue
            if idx in context_index_set and normalize_word(tokens[idx]) not in FUNCTION_WORDS:
                dependency_indices.append(idx)

        seen = set()
        unique_indices = []
        for idx in dependency_indices:
            if idx not in seen:
                seen.add(idx)
                unique_indices.append(idx)
        return unique_indices

    def extract_phrase_entries(
        self,
        tokens: list[str],
        target_index: int,
    ) -> list[tuple[tuple[int, int], str]]:
        if not self.use_phrase_graph_nodes:
            return []

        phrase_entries: list[tuple[tuple[int, int], str]] = []
        left = max(0, target_index - (self.max_phrase_size - 1))
        right = min(len(tokens), target_index + self.max_phrase_size)

        for start in range(left, target_index + 1):
            for end in range(target_index + 1, min(right, start + self.max_phrase_size) + 1):
                if not (start <= target_index < end):
                    continue
                phrase_tokens = tokens[start:end]
                if len(phrase_tokens) < 2:
                    continue
                if any(CLAUSE_BREAK_RE.match(token) for token in phrase_tokens):
                    continue

                content_words = [token for token in phrase_tokens if is_valid_graph_word(token)]
                if len(content_words) < 2:
                    continue

                normalized_targets = [normalize_word(token) for token in phrase_tokens if token is not None]
                if sum(token not in FUNCTION_WORDS for token in normalized_targets if token) < 2:
                    continue

                phrase_text = " ".join(phrase_tokens)
                phrase_entries.append(((start, end), phrase_text))

        seen_spans = set()
        unique_entries = []
        for span, phrase_text in phrase_entries:
            if span not in seen_spans:
                seen_spans.add(span)
                unique_entries.append((span, phrase_text))
        return unique_entries

    def build_graph(self, sentence: str, target_index: int, target_pos_tag: str | None = None) -> GraphSample:
        tokens = sentence.split()
        safe_target_index = min(max(target_index, 0), len(tokens) - 1)
        target_word = tokens[safe_target_index]

        if not self.use_graph_structure:
            return GraphSample(
                node_words=[target_word],
                node_types=[0],
                node_word_indices=[safe_target_index],
                node_word_spans=[(safe_target_index, safe_target_index + 1)],
                node_input_ids=[self.tokenize_word(target_word)],
                edge_index=[],
                edge_type=[],
            )

        context_entries = self.extract_context_words(tokens, safe_target_index)
        context_indices = [idx for idx, _ in context_entries]
        context_words = [word for _, word in context_entries]
        phrase_entries = self.extract_phrase_entries(tokens, safe_target_index)
        phrase_spans = [span for span, _ in phrase_entries]
        phrase_words = [phrase_text for _, phrase_text in phrase_entries]
        dependency_word_indices = self.extract_target_dependency_indices(tokens, safe_target_index, context_indices)
        sample_knowledge_items: list[SampleKnowledge | None] = []
        knowledge_words: list[str] = []
        if self.external_knowledge is not None:
            sample_knowledge_items.append(
                self.external_knowledge.build_sample_knowledge(
                    target_word,
                    context_entries,
                    target_pos=target_pos_tag,
                )
            )
        if self.wordnet_knowledge is not None:
            sample_knowledge_items.append(
                self.wordnet_knowledge.build_sample_knowledge(
                    target_word,
                    context_entries,
                    target_pos=target_pos_tag,
                )
            )
        sample_knowledge = merge_sample_knowledge(sample_knowledge_items)
        if sample_knowledge is not None:
            knowledge_words = [item.label for item in sample_knowledge.domain_candidates]
        target_key = lemmatize_word(target_word) if self.use_lemma_literal_neighbors else normalize_word(target_word)
        literal_words = self.literal_neighbors.get(target_key, [])[: self.max_literal_neighbors]

        node_words = [target_word] + context_words + phrase_words + literal_words + knowledge_words
        node_types = (
            [self.target_node_type_id]
            + [self.context_node_type_id] * len(context_words)
            + ([self.phrase_node_type_id] * len(phrase_words) if self.phrase_node_type_id is not None else [])
            + [self.literal_node_type_id] * len(literal_words)
            + ([self.knowledge_node_type_id] * len(knowledge_words) if self.knowledge_node_type_id is not None else [])
        )
        node_word_indices = (
            [safe_target_index]
            + context_indices
            + [safe_target_index] * len(phrase_words)
            + [-1] * len(literal_words)
            + [-1] * len(knowledge_words)
        )
        node_word_spans = (
            [(safe_target_index, safe_target_index + 1)]
            + [(idx, idx + 1) for idx in context_indices]
            + phrase_spans
            + [None] * len(literal_words)
            + [None] * len(knowledge_words)
        )
        node_input_ids = [self.tokenize_word(word) for word in node_words]

        edge_index: list[list[int]] = []
        edge_type: list[int] = []

        context_offset = 1
        phrase_offset = context_offset + len(context_words)
        literal_offset = phrase_offset + len(phrase_words)
        knowledge_offset = literal_offset + len(literal_words)
        context_index_to_node_idx = {word_idx: context_offset + idx for idx, word_idx in enumerate(context_indices)}

        for idx in range(len(context_words)):
            node_idx = context_offset + idx
            edge_index.extend([[0, node_idx], [node_idx, 0]])
            edge_type.extend([self.target_context_relation_id, self.target_context_relation_id])

        phrase_span_to_node_idx = {}
        for idx, phrase_span in enumerate(phrase_spans):
            node_idx = phrase_offset + idx
            phrase_span_to_node_idx[phrase_span] = node_idx
            edge_index.extend([[0, node_idx], [node_idx, 0]])
            assert self.target_phrase_relation_id is not None
            edge_type.extend([self.target_phrase_relation_id, self.target_phrase_relation_id])
            phrase_start, phrase_end = phrase_span
            for word_idx in range(phrase_start, phrase_end):
                if word_idx == safe_target_index:
                    continue
                context_node_idx = context_index_to_node_idx.get(word_idx)
                if context_node_idx is not None:
                    edge_index.extend([[node_idx, context_node_idx], [context_node_idx, node_idx]])
                    assert self.phrase_context_relation_id is not None
                    edge_type.extend([self.phrase_context_relation_id, self.phrase_context_relation_id])

        for idx in range(len(literal_words)):
            node_idx = literal_offset + idx
            edge_index.extend([[0, node_idx], [node_idx, 0]])
            edge_type.extend([self.target_literal_relation_id, self.target_literal_relation_id])

        for c_idx, context_word in enumerate(context_words):
            context_node_idx = context_offset + c_idx
            context_emb = self.get_word_embedding(context_word)
            for l_idx, literal_word in enumerate(literal_words):
                literal_node_idx = literal_offset + l_idx
                literal_emb = self.get_word_embedding(literal_word)
                similarity = torch.dot(context_emb, literal_emb).item()
                if similarity >= self.similarity_threshold:
                    edge_index.extend([[context_node_idx, literal_node_idx], [literal_node_idx, context_node_idx]])
                    edge_type.extend([self.context_literal_relation_id, self.context_literal_relation_id])

        if self.use_target_dependency_edges:
            for word_idx in dependency_word_indices:
                node_idx = context_index_to_node_idx[word_idx]
                edge_index.extend([[0, node_idx], [node_idx, 0]])
                assert self.target_dependency_relation_id is not None
                edge_type.extend([self.target_dependency_relation_id, self.target_dependency_relation_id])

        if sample_knowledge is not None and knowledge_words:
            knowledge_id_to_node_idx = {
                candidate.domain_id: knowledge_offset + idx
                for idx, candidate in enumerate(sample_knowledge.domain_candidates)
            }

            for domain_id in sample_knowledge.target_domain_ids:
                knowledge_node_idx = knowledge_id_to_node_idx.get(domain_id)
                if knowledge_node_idx is None:
                    continue
                edge_index.extend([[0, knowledge_node_idx], [knowledge_node_idx, 0]])
                assert self.target_knowledge_relation_id is not None
                edge_type.extend([self.target_knowledge_relation_id, self.target_knowledge_relation_id])

            for context_word_idx, domain_id in sample_knowledge.context_links:
                context_node_idx = context_index_to_node_idx.get(context_word_idx)
                knowledge_node_idx = knowledge_id_to_node_idx.get(domain_id)
                if context_node_idx is None or knowledge_node_idx is None:
                    continue
                edge_index.extend([[context_node_idx, knowledge_node_idx], [knowledge_node_idx, context_node_idx]])
                assert self.context_knowledge_relation_id is not None
                edge_type.extend([self.context_knowledge_relation_id, self.context_knowledge_relation_id])

            for source_domain_id, target_domain_id in sample_knowledge.domain_edges:
                source_node_idx = knowledge_id_to_node_idx.get(source_domain_id)
                target_node_idx = knowledge_id_to_node_idx.get(target_domain_id)
                if source_node_idx is None or target_node_idx is None:
                    continue
                edge_index.extend([[source_node_idx, target_node_idx], [target_node_idx, source_node_idx]])
                assert self.knowledge_knowledge_relation_id is not None
                edge_type.extend([self.knowledge_knowledge_relation_id, self.knowledge_knowledge_relation_id])

        return GraphSample(
            node_words=node_words,
            node_types=node_types,
            node_word_indices=node_word_indices,
            node_word_spans=node_word_spans,
            node_input_ids=node_input_ids,
            edge_index=edge_index,
            edge_type=edge_type,
        )
