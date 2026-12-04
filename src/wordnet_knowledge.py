from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

from .knowledge import DomainCandidate, SampleKnowledge, normalize_text, simple_lemma


class WordNetBasicMeaningKnowledge:
    def __init__(
        self,
        data_dir: str | Path | None = None,
        max_target_synsets: int = 1,
        use_hypernym_nodes: bool = True,
        max_hypernyms: int = 1,
        include_examples: bool = False,
    ) -> None:
        self.data_dir = Path(data_dir).resolve() if data_dir else None
        self.max_target_synsets = max_target_synsets
        self.use_hypernym_nodes = use_hypernym_nodes
        self.max_hypernyms = max_hypernyms
        self.include_examples = include_examples
        self.synset_cache: dict[tuple[str, str | None], list] = {}
        self._nltk = None
        self._wn = None
        self._ensure_wordnet_loaded()

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_nltk"] = None
        state["_wn"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._nltk = None
        self._wn = None

    def _ensure_wordnet_loaded(self) -> None:
        if self._wn is not None and self._nltk is not None:
            return

        try:
            import nltk
            from nltk.corpus import wordnet as wn
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "nltk is required for WordNet knowledge. Install requirements.txt first."
            ) from exc

        self._nltk = nltk
        self._wn = wn

        if self.data_dir is not None:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            data_dir_str = str(self.data_dir)
            if data_dir_str not in self._nltk.data.path:
                self._nltk.data.path.insert(0, data_dir_str)
            corpora_dir_str = str((self.data_dir / "corpora").resolve())
            if corpora_dir_str not in self._nltk.data.path:
                self._nltk.data.path.insert(0, corpora_dir_str)

        try:
            self._wn.ensure_loaded()
        except Exception as exc:
            if self.data_dir is not None:
                self._extract_downloaded_archives()
                try:
                    self._wn.ensure_loaded()
                except Exception:
                    hint = "python tools/download_wordnet_resources.py --output_dir data/wordnet"
                    raise LookupError(f"WordNet data not found. Run `{hint}` first.") from exc
            else:
                hint = "python tools/download_wordnet_resources.py --output_dir data/wordnet"
                raise LookupError(f"WordNet data not found. Run `{hint}` first.") from exc

    def _extract_downloaded_archives(self) -> None:
        assert self.data_dir is not None
        corpora_dir = self.data_dir / "corpora"
        if not corpora_dir.exists():
            return
        for archive_name in ("wordnet.zip", "omw-1.4.zip"):
            archive_path = corpora_dir / archive_name
            target_dir = corpora_dir / archive_name.replace(".zip", "")
            if not archive_path.exists() or target_dir.exists():
                continue
            with ZipFile(archive_path) as zip_file:
                zip_file.extractall(corpora_dir)

    def _map_pos(self, target_pos: str | None) -> str | None:
        self._ensure_wordnet_loaded()
        if not target_pos:
            return None
        normalized = target_pos.upper()
        if normalized in {"ADJ"} or normalized.startswith("JJ"):
            return self._wn.ADJ
        if normalized in {"ADV"} or normalized.startswith("RB"):
            return self._wn.ADV
        if normalized in {"VERB", "AUX"} or normalized.startswith("VB"):
            return self._wn.VERB
        if normalized in {"NOUN", "PROPN", "PRON", "NUM"} or normalized.startswith(("NN", "PRP", "CD")):
            return self._wn.NOUN
        return None

    def _candidate_forms(self, word: str, wn_pos: str | None) -> list[str]:
        self._ensure_wordnet_loaded()
        normalized = normalize_text(word)
        forms: list[str] = []
        seen: set[str] = set()

        def add_form(value: str | None) -> None:
            if not value:
                return
            cleaned = normalize_text(value)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                forms.append(cleaned)

        add_form(normalized)
        add_form(simple_lemma(normalized))
        add_form(self._wn.morphy(normalized, wn_pos) if wn_pos else self._wn.morphy(normalized))
        return forms

    def _lookup_synsets(self, target_word: str, target_pos: str | None) -> list:
        self._ensure_wordnet_loaded()
        normalized = normalize_text(target_word)
        cache_key = (normalized, target_pos)
        if cache_key in self.synset_cache:
            return self.synset_cache[cache_key]

        wn_pos = self._map_pos(target_pos)
        forms = self._candidate_forms(target_word, wn_pos)
        synsets: list = []
        seen: set[str] = set()

        def add_synsets(form: str, pos: str | None = None) -> None:
            for synset in self._wn.synsets(form, pos=pos):
                synset_name = synset.name()
                if synset_name in seen:
                    continue
                seen.add(synset_name)
                synsets.append(synset)

        if wn_pos is not None:
            for form in forms:
                add_synsets(form, wn_pos)

        if not synsets:
            for form in forms:
                add_synsets(form, None)

        self.synset_cache[cache_key] = synsets[: self.max_target_synsets]
        return self.synset_cache[cache_key]

    def _build_node_text(self, synset) -> str:
        lemma_text = ", ".join(lemma.replace("_", " ") for lemma in synset.lemma_names()[:3])
        definition = synset.definition().strip()
        lexname = synset.lexname().replace(".", " ")
        pieces = [piece for piece in [lemma_text, definition, f"type {lexname}"] if piece]
        if self.include_examples and synset.examples():
            pieces.append(f"example {synset.examples()[0]}")
        return ". ".join(pieces)

    def build_basic_meaning_text(self, target_word: str, target_pos: str | None = None) -> str | None:
        synsets = self._lookup_synsets(target_word, target_pos)
        if not synsets:
            return None

        pieces: list[str] = []
        for synset in synsets:
            pieces.append(f"basic meaning {self._build_node_text(synset)}")
            if self.use_hypernym_nodes and self.max_hypernyms > 0:
                for hypernym in synset.hypernyms()[: self.max_hypernyms]:
                    pieces.append(f"broader meaning {self._build_node_text(hypernym)}")

        return " ".join(piece for piece in pieces if piece)

    def build_sample_knowledge(
        self,
        target_word: str,
        context_entries: list[tuple[int, str]],
        target_pos: str | None = None,
    ) -> SampleKnowledge:
        del context_entries
        synsets = self._lookup_synsets(target_word, target_pos)
        if not synsets:
            return SampleKnowledge(domain_candidates=[], target_domain_ids=[], context_links=[], domain_edges=[])

        candidates: list[DomainCandidate] = []
        target_domain_ids: list[str] = []
        domain_edges: list[tuple[str, str]] = []
        seen_domain_ids: set[str] = set()
        matched_word = normalize_text(target_word)

        def add_candidate(domain_id: str, node_text: str, score: float, match_type: str) -> None:
            if domain_id in seen_domain_ids:
                return
            candidates.append(
                DomainCandidate(
                    domain_id=domain_id,
                    label=node_text,
                    score=score,
                    matched_word=matched_word,
                    match_type=match_type,
                )
            )
            seen_domain_ids.add(domain_id)

        for synset_idx, synset in enumerate(synsets):
            synset_id = f"wn:{synset.name()}"
            add_candidate(
                domain_id=synset_id,
                node_text=self._build_node_text(synset),
                score=max(1.0 - 0.05 * synset_idx, 0.5),
                match_type="wordnet_synset",
            )
            target_domain_ids.append(synset_id)

            if not self.use_hypernym_nodes or self.max_hypernyms == 0:
                continue

            hypernyms = synset.hypernyms()[: self.max_hypernyms]
            for hypernym_idx, hypernym in enumerate(hypernyms):
                hypernym_id = f"wn:{hypernym.name()}"
                add_candidate(
                    domain_id=hypernym_id,
                    node_text=self._build_node_text(hypernym),
                    score=max(0.8 - 0.05 * hypernym_idx, 0.4),
                    match_type="wordnet_hypernym",
                )
                domain_edges.append((synset_id, hypernym_id))

        return SampleKnowledge(
            domain_candidates=candidates,
            target_domain_ids=target_domain_ids,
            context_links=[],
            domain_edges=sorted(set(domain_edges)),
        )
