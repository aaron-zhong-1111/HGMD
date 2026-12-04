from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


TOKEN_RE = re.compile(r"[a-z0-9']+")
IGNORED_MATCH_TOKENS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "up",
    "with",
}


def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.replace("_", " ")
    text = re.sub(r"(^[^\w]+|[^\w]+$)", "", text)
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize_text(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


def simple_lemma(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("es"):
        return token[:-2]
    if len(token) > 2 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


@dataclass
class DomainCandidate:
    domain_id: str
    label: str
    score: float
    matched_word: str
    match_type: str


@dataclass
class SampleKnowledge:
    domain_candidates: list[DomainCandidate]
    target_domain_ids: list[str]
    context_links: list[tuple[int, str]]
    domain_edges: list[tuple[str, str]]


class ExternalMetaphorKnowledge:
    def __init__(
        self,
        knowledge_path: str | Path,
        tokenizer: Any,
        embedding_weight: torch.Tensor,
        similarity_threshold: float = 0.45,
        max_target_domains: int = 2,
        max_context_domains: int = 4,
        target_only: bool = False,
        require_lexical_target_match: bool = False,
        require_target_anchor: bool = False,
        allow_embedding_match: bool = True,
        use_context_links: bool = True,
        use_domain_edges: bool = True,
    ) -> None:
        self.knowledge_path = Path(knowledge_path)
        if not self.knowledge_path.exists():
            raise FileNotFoundError(f"External knowledge file not found: {self.knowledge_path}")

        with self.knowledge_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        self.domains = payload["domains"]
        self.edges = payload["edges"]
        self.tokenizer = tokenizer
        self.embedding_weight = embedding_weight.cpu()
        self.similarity_threshold = similarity_threshold
        self.max_target_domains = max_target_domains
        self.max_context_domains = max_context_domains
        self.target_only = target_only
        self.require_lexical_target_match = require_lexical_target_match
        self.require_target_anchor = require_target_anchor
        self.allow_embedding_match = allow_embedding_match
        self.use_context_links = use_context_links
        self.use_domain_edges = use_domain_edges
        self.embedding_similarity_threshold = max(self.similarity_threshold + 0.15, 0.60)

        self.domain_index_by_id = {item["id"]: idx for idx, item in enumerate(self.domains)}
        self.domain_labels = {item["id"]: item["label"] for item in self.domains}
        self.domain_tokens = {item["id"]: item["tokens"] for item in self.domains}
        self.wordpiece_cache: dict[str, list[int]] = {}
        self.word_embedding_cache: dict[str, torch.Tensor] = {}
        self.word_candidate_cache: dict[str, list[DomainCandidate]] = {}
        self.token_to_domain_ids: defaultdict[str, set[str]] = defaultdict(set)
        for domain in self.domains:
            for token in domain["tokens"]:
                if len(token) < 3 or token in IGNORED_MATCH_TOKENS:
                    continue
                self.token_to_domain_ids[token].add(domain["id"])
                lemma = simple_lemma(token)
                if len(lemma) >= 3 and lemma not in IGNORED_MATCH_TOKENS:
                    self.token_to_domain_ids[lemma].add(domain["id"])

        self.domain_embeddings = self._build_domain_embedding_matrix()
        self.adjacency = self._build_adjacency()

    def _build_domain_embedding_matrix(self) -> torch.Tensor:
        vectors = []
        for domain in self.domains:
            ids = self.tokenize_phrase(domain["canonical_name"] or domain["label"])
            ids_tensor = torch.tensor(ids, dtype=torch.long)
            vector = self.embedding_weight[ids_tensor].mean(dim=0)
            vectors.append(F.normalize(vector, dim=0))
        return torch.stack(vectors, dim=0)

    def _build_adjacency(self) -> dict[str, set[str]]:
        adjacency: defaultdict[str, set[str]] = defaultdict(set)
        for edge in self.edges:
            source = edge["source"]
            target = edge["target"]
            if source not in self.domain_index_by_id or target not in self.domain_index_by_id:
                continue
            adjacency[source].add(target)
            adjacency[target].add(source)
        return dict(adjacency)

    def tokenize_phrase(self, text: str) -> list[int]:
        normalized = normalize_text(text) or text.lower()
        if normalized not in self.wordpiece_cache:
            ids = self.tokenizer.encode(normalized, add_special_tokens=False)
            if not ids:
                ids = [self.tokenizer.unk_token_id]
            self.wordpiece_cache[normalized] = ids
        return self.wordpiece_cache[normalized]

    def get_phrase_embedding(self, text: str) -> torch.Tensor:
        normalized = normalize_text(text) or text.lower()
        if normalized not in self.word_embedding_cache:
            ids = self.tokenize_phrase(normalized)
            ids_tensor = torch.tensor(ids, dtype=torch.long)
            vector = self.embedding_weight[ids_tensor].mean(dim=0)
            self.word_embedding_cache[normalized] = F.normalize(vector, dim=0)
        return self.word_embedding_cache[normalized]

    def _lexical_bonus(self, word: str, domain_id: str) -> float:
        domain_tokens = self.domain_tokens[domain_id]
        lemma = simple_lemma(word)
        if word in domain_tokens or lemma in domain_tokens:
            return 0.18
        if any(token.startswith(word) or word.startswith(token) for token in domain_tokens if len(token) >= 4):
            return 0.08
        return 0.0

    def _lexical_match_score(self, word: str, domain_id: str) -> float:
        domain = self.domains[self.domain_index_by_id[domain_id]]
        domain_name = normalize_text(domain["canonical_name"] or domain["label"])
        domain_tokens = self.domain_tokens[domain_id]
        lemma = simple_lemma(word)
        if word == domain_name:
            return 1.25
        if lemma == domain_name:
            return 1.20

        score = 1.0
        if len(domain_tokens) == 1:
            score += 0.12
        if word not in domain_tokens and lemma in domain_tokens:
            score -= 0.03
        score -= min(len(domain_tokens), 10) * 0.01
        return score

    def _score_word_against_domains(self, word: str, top_k: int) -> list[DomainCandidate]:
        normalized = normalize_text(word)
        if not normalized:
            return []
        if normalized in self.word_candidate_cache and len(self.word_candidate_cache[normalized]) >= top_k:
            return self.word_candidate_cache[normalized][:top_k]

        candidates: dict[str, DomainCandidate] = {}
        lexical_domain_ids = self.token_to_domain_ids.get(normalized, set()) | self.token_to_domain_ids.get(
            simple_lemma(normalized),
            set(),
        )
        for domain_id in lexical_domain_ids:
            domain = self.domains[self.domain_index_by_id[domain_id]]
            boosted_score = self._lexical_match_score(normalized, domain_id)
            existing = candidates.get(domain_id)
            if existing is None or boosted_score > existing.score:
                candidates[domain_id] = DomainCandidate(
                    domain_id=domain_id,
                    label=domain["label"],
                    score=boosted_score,
                    matched_word=normalized,
                    match_type="lexical",
                )

        if not candidates and self.allow_embedding_match:
            word_embedding = self.get_phrase_embedding(normalized)
            scores = torch.mv(self.domain_embeddings, word_embedding)
            preselect_k = min(max(top_k * 8, 24), scores.numel())
            top_scores, top_indices = torch.topk(scores, preselect_k)
            for raw_score, domain_idx in zip(top_scores.tolist(), top_indices.tolist()):
                domain = self.domains[domain_idx]
                domain_id = domain["id"]
                boosted_score = raw_score + self._lexical_bonus(normalized, domain_id)
                if boosted_score < self.embedding_similarity_threshold:
                    continue
                candidates[domain_id] = DomainCandidate(
                    domain_id=domain_id,
                    label=domain["label"],
                    score=boosted_score,
                    matched_word=normalized,
                    match_type="embedding",
                )

        ranked = sorted(
            candidates.values(),
            key=lambda item: (-item.score, len(self.domain_tokens[item.domain_id]), item.domain_id),
        )
        self.word_candidate_cache[normalized] = ranked[: max(top_k, 12)]
        return self.word_candidate_cache[normalized][:top_k]

    def build_sample_knowledge(
        self,
        target_word: str,
        context_entries: list[tuple[int, str]],
        target_pos: str | None = None,
    ) -> SampleKnowledge:
        del target_pos
        target_candidates = self._score_word_against_domains(target_word, self.max_target_domains)
        if self.require_lexical_target_match:
            target_candidates = [candidate for candidate in target_candidates if candidate.match_type == "lexical"]
        if self.require_target_anchor and not target_candidates:
            return SampleKnowledge(domain_candidates=[], target_domain_ids=[], context_links=[], domain_edges=[])

        if self.target_only:
            target_domain_ids = [candidate.domain_id for candidate in target_candidates]
            return SampleKnowledge(
                domain_candidates=target_candidates,
                target_domain_ids=target_domain_ids,
                context_links=[],
                domain_edges=[],
            )

        context_best_by_domain: dict[str, DomainCandidate] = {}
        context_links: list[tuple[int, str]] = []
        if self.use_context_links:
            for context_idx, context_word in context_entries:
                top_candidates = self._score_word_against_domains(context_word, 1)
                if not top_candidates:
                    continue
                best_candidate = top_candidates[0]
                context_links.append((context_idx, best_candidate.domain_id))
                current_best = context_best_by_domain.get(best_candidate.domain_id)
                if current_best is None or best_candidate.score > current_best.score:
                    context_best_by_domain[best_candidate.domain_id] = best_candidate

        ordered_candidates: list[DomainCandidate] = []
        seen_domain_ids: set[str] = set()

        for candidate in target_candidates:
            if candidate.domain_id not in seen_domain_ids:
                ordered_candidates.append(candidate)
                seen_domain_ids.add(candidate.domain_id)

        ranked_context_candidates = sorted(context_best_by_domain.values(), key=lambda item: item.score, reverse=True)
        for candidate in ranked_context_candidates[: self.max_context_domains]:
            if candidate.domain_id not in seen_domain_ids:
                ordered_candidates.append(candidate)
                seen_domain_ids.add(candidate.domain_id)

        domain_edges: set[tuple[str, str]] = set()
        if self.use_domain_edges:
            selected_domain_ids = [candidate.domain_id for candidate in ordered_candidates]
            for source_id in selected_domain_ids:
                linked_ids = self.adjacency.get(source_id, set())
                for target_id in selected_domain_ids:
                    if source_id == target_id or target_id not in linked_ids:
                        continue
                    domain_edges.add(tuple(sorted((source_id, target_id))))

        deduped_domain_edges = sorted(domain_edges)
        filtered_context_links = [(idx, domain_id) for idx, domain_id in context_links if domain_id in seen_domain_ids]

        return SampleKnowledge(
            domain_candidates=ordered_candidates,
            target_domain_ids=[candidate.domain_id for candidate in target_candidates if candidate.domain_id in seen_domain_ids],
            context_links=filtered_context_links,
            domain_edges=deduped_domain_edges,
        )
