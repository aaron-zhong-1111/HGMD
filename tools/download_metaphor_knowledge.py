from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import requests
from PyPDF2 import PdfReader


MAPPING_METAPHOR_URL = "https://mappingmetaphor.arts.gla.ac.uk/ajax/getJSON-aggregated.php?mType=strong"
MASTER_METAPHOR_LIST_URL = "https://araw.mede.uic.edu/~alansz/metaphor/METAPHORLIST.pdf"
USER_AGENT = "Mozilla/5.0 (compatible; THMN-KnowledgeDownloader/1.0)"

LIGATURE_MAP = str.maketrans(
    {
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and preprocess external metaphor knowledge resources.")
    parser.add_argument("--output_dir", type=str, default="data/knowledge")
    return parser.parse_args()


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def translate_text(text: str) -> str:
    text = text.translate(LIGATURE_MAP)
    text = text.replace("鈥檚", "'s")
    text = text.replace("бп", "")
    text = text.replace("бо", "")
    return text


def clean_text(text: str) -> str:
    text = translate_text(text)
    return normalize_space(text)


def canonicalize_domain_name(text: str) -> str:
    text = clean_text(text)
    text = re.sub(r"^metaphor\.", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\d+[A-Z]?_", "", text)
    text = text.replace("_", " ")
    text = text.replace("/", " ")
    text = text.replace("-", " ")
    text = re.sub(r"[^a-zA-Z0-9' ]+", " ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip(" .'")
    return text


def pretty_domain_label(canonical_name: str) -> str:
    words = []
    for token in canonical_name.split():
        if token in {"and", "of", "the", "to", "or", "for", "on", "in"}:
            words.append(token)
        else:
            words.append(token.capitalize())
    return " ".join(words)


def tokenize_domain_text(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", canonicalize_domain_name(text))


def download_file(url: str, path: Path, verify: bool = True) -> None:
    response = requests.get(url, timeout=90, headers={"User-Agent": USER_AGENT}, verify=verify)
    response.raise_for_status()
    path.write_bytes(response.content)


def download_json(url: str, path: Path) -> list[dict]:
    response = requests.get(url, timeout=90, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    path.write_text(response.text, encoding="utf-8")
    return response.json()


def extract_pdf_text(pdf_path: Path, text_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    chunks: list[str] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = translate_text(page.extract_text() or "")
        chunks.append(f"===== PAGE {page_idx} =====")
        for line in raw_text.splitlines():
            cleaned_line = normalize_space(line)
            if cleaned_line:
                chunks.append(cleaned_line)
        chunks.append("")
    full_text = "\n".join(chunks)
    text_path.write_text(full_text, encoding="utf-8")
    return full_text


def parse_master_metaphor_list(text: str) -> list[dict[str, str | int]]:
    current_page = 0
    seen: set[tuple[str, str, int]] = set()
    mappings: list[dict[str, str | int]] = []
    invalid_start_tokens = {
        "a",
        "an",
        "and",
        "as",
        "at",
        "because",
        "he",
        "her",
        "hers",
        "his",
        "how",
        "i",
        "is",
        "if",
        "in",
        "it",
        "its",
        "my",
        "our",
        "she",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "those",
        "uses",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "you",
        "your",
    }
    invalid_line_fragments = {
        "alternate names",
        "bibliography",
        "entailments",
        "examples",
        "knowledge structures",
        "note:",
        "related metaphors",
        "see file",
        "source domain",
        "target domain",
    }

    line_pattern = re.compile(
        r"^(?:(?:\d+\.|Special case \d+:|Special sub-case \d+:)\s*)?(.+?)\s+(is|are)\s+(.+?)\.?$",
        flags=re.IGNORECASE,
    )

    def capitalized_token_ratio(fragment: str) -> float:
        tokens = re.findall(r"[A-Za-z][A-Za-z'/-]*", fragment)
        if not tokens:
            return 0.0
        capitalized = sum(token[0].isupper() or token.isupper() for token in tokens)
        return capitalized / len(tokens)

    for raw_line in text.splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        page_match = re.match(r"^===== PAGE (\d+) =====$", raw_line)
        if page_match:
            current_page = int(page_match.group(1))
            continue

        line = clean_text(raw_line)
        if len(line) < 8 or len(line) > 140:
            continue
        if line.startswith("Table of Contents") or line == "INDEX":
            continue
        if any(fragment in line.lower() for fragment in invalid_line_fragments):
            continue
        if "?" in line or "!" in line or '"' in line:
            continue

        match = line_pattern.match(line)
        if not match:
            continue

        target = match.group(1).strip(" -:;")
        linker = match.group(2).lower()
        source = match.group(3).strip(" -:;")
        if any(fragment in target.lower() for fragment in {"see file", "note"}) or any(
            fragment in source.lower() for fragment in {"see file", "note"}
        ):
            continue

        target_canonical = canonicalize_domain_name(target)
        source_canonical = canonicalize_domain_name(source)
        if not target_canonical or not source_canonical or target_canonical == source_canonical:
            continue

        target_tokens = tokenize_domain_text(target_canonical)
        source_tokens = tokenize_domain_text(source_canonical)
        if not target_tokens or not source_tokens:
            continue
        if len(target_tokens) > 8 or len(source_tokens) > 8:
            continue
        if target_tokens[0] in invalid_start_tokens or source_tokens[0] in invalid_start_tokens:
            continue
        if any(token.isdigit() or token[0].isdigit() for token in target_tokens + source_tokens):
            continue
        if any(len(token) == 1 for token in target_tokens + source_tokens):
            continue
        if target_canonical.startswith("alter nate names") or source_canonical.startswith("alter nate names"):
            continue
        if capitalized_token_ratio(target) < 0.5 or capitalized_token_ratio(source) < 0.5:
            continue

        statement = f"{target} {linker} {source}"
        key = (target_canonical, source_canonical, current_page)
        if key in seen:
            continue
        seen.add(key)
        mappings.append(
            {
                "target": target_canonical,
                "source": source_canonical,
                "target_label": pretty_domain_label(target_canonical),
                "source_label": pretty_domain_label(source_canonical),
                "statement": statement,
                "page": current_page,
                "resource": "master_metaphor_list",
            }
        )

    return mappings


def build_processed_knowledge(mapping_graph: list[dict], master_mappings: list[dict]) -> dict:
    domains: dict[str, dict] = {}
    edges: list[dict] = []
    domain_sources: defaultdict[str, set[str]] = defaultdict(set)
    domain_aliases: defaultdict[str, set[str]] = defaultdict(set)

    def register_domain(domain_name: str, label: str, resource: str) -> None:
        canonical = canonicalize_domain_name(domain_name)
        if not canonical:
            return
        if canonical not in domains:
            domains[canonical] = {
                "id": canonical,
                "label": label or pretty_domain_label(canonical),
                "canonical_name": canonical,
                "tokens": tokenize_domain_text(canonical),
                "resources": [],
                "aliases": [],
            }
        domain_sources[canonical].add(resource)
        domain_aliases[canonical].add(label or pretty_domain_label(canonical))

    for node in mapping_graph:
        source_name = canonicalize_domain_name(node["name"])
        register_domain(source_name, pretty_domain_label(source_name), "mapping_metaphor")
        for imported in node.get("imports", []):
            target_name = canonicalize_domain_name(imported)
            register_domain(target_name, pretty_domain_label(target_name), "mapping_metaphor")
            edges.append(
                {
                    "source": source_name,
                    "target": target_name,
                    "relation": "domain_association",
                    "resource": "mapping_metaphor",
                    "weight": 1.0,
                }
            )

    for item in master_mappings:
        target = str(item["target"])
        source = str(item["source"])
        register_domain(target, str(item["target_label"]), "master_metaphor_list")
        register_domain(source, str(item["source_label"]), "master_metaphor_list")
        edges.append(
            {
                "source": target,
                "target": source,
                "relation": "conceptual_mapping",
                "resource": "master_metaphor_list",
                "weight": 1.0,
                "statement": item["statement"],
                "page": item["page"],
            }
        )

    for domain_id, payload in domains.items():
        payload["resources"] = sorted(domain_sources[domain_id])
        payload["aliases"] = sorted(domain_aliases[domain_id])

    deduped_edges: list[dict] = []
    seen_edges: set[tuple[str, str, str, str]] = set()
    for edge in edges:
        key = (edge["source"], edge["target"], edge["relation"], edge["resource"])
        if key in seen_edges:
            continue
        seen_edges.add(key)
        deduped_edges.append(edge)

    return {
        "metadata": {
            "mapping_metaphor_url": MAPPING_METAPHOR_URL,
            "master_metaphor_list_url": MASTER_METAPHOR_LIST_URL,
            "domain_count": len(domains),
            "edge_count": len(deduped_edges),
            "master_metaphor_mapping_count": len(master_mappings),
        },
        "domains": sorted(domains.values(), key=lambda item: item["id"]),
        "edges": deduped_edges,
        "master_metaphor_mappings": master_mappings,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    raw_dir = output_dir / "raw"
    processed_dir = output_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    mapping_raw_path = raw_dir / "mapping_metaphor_aggregated_strong.json"
    mapping_graph = download_json(MAPPING_METAPHOR_URL, mapping_raw_path)

    master_pdf_path = raw_dir / "master_metaphor_list.pdf"
    download_file(MASTER_METAPHOR_LIST_URL, master_pdf_path, verify=False)

    master_text_path = raw_dir / "master_metaphor_list.txt"
    master_text = extract_pdf_text(master_pdf_path, master_text_path)
    master_mappings = parse_master_metaphor_list(master_text)

    processed_payload = build_processed_knowledge(mapping_graph, master_mappings)
    processed_path = processed_dir / "external_metaphor_knowledge.json"
    processed_path.write_text(json.dumps(processed_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "raw_mapping_path": str(mapping_raw_path),
                "raw_master_pdf_path": str(master_pdf_path),
                "processed_path": str(processed_path),
                "domain_count": processed_payload["metadata"]["domain_count"],
                "edge_count": processed_payload["metadata"]["edge_count"],
                "master_metaphor_mapping_count": processed_payload["metadata"]["master_metaphor_mapping_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
