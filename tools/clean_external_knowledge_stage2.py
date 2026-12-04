from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any


BAD_START_TOKENS = {"with", "of", "to", "for"}
BAD_END_TOKENS = {"a", "an", "the", "of", "to", "with", "for", "that"}


SPLIT_MAPPINGS: list[dict[str, Any]] = [
    {
        "statement": "STATES are LOCATIONS and PROPERTIES ARE POSSESSION",
        "page": 10,
        "pairs": [("states", "locations"), ("properties", "possession")],
    },
    {
        "statement": "FAILURE is DEATH/ SUCCESS IS LIFE",
        "page": 70,
        "pairs": [("failure", "death"), ("success", "life")],
    },
    {
        "statement": "SEEING is TOUCHING, EYES ARE LIMBS",
        "page": 132,
        "pairs": [("seeing", "touching"), ("eyes", "limbs")],
    },
    {
        "statement": "Coherent with GOOD is UP ,EMOTIONAL STABILITY IS contact with",
        "page": 150,
        "pairs": [("coherent with good", "up")],
    },
    {
        "statement": "EMOTIONAL STABILITY is BALANCE, and EMOTIONAL STABILITY IS",
        "page": 151,
        "pairs": [("emotional stability", "balance")],
    },
    {
        "statement": "STABILITY is BALANCE and EMOTIONAL STABILITY IS contact with",
        "page": 151,
        "pairs": [("stability", "balance")],
    },
    {
        "statement": "BELIEFS are CHILDREN, BELIEFS ARE POSSESSIONS)",
        "page": 155,
        "pairs": [("beliefs", "children"), ("beliefs", "possessions")],
    },
    {
        "statement": "MORAL is UP / IMMORAL IS DOWN",
        "page": 190,
        "pairs": [("moral", "up"), ("immoral", "down")],
    },
    {
        "statement": "GOOD is UP / BAD IS DOWN",
        "page": 190,
        "pairs": [("good", "up"), ("bad", "down")],
    },
    {
        "statement": "GOODNESS is LIGHT / BADNESS IS DARKNESS",
        "page": 193,
        "pairs": [("goodness", "light"), ("badness", "darkness")],
    },
    {
        "statement": "GOODNESS is WHITE/ BADNESS IS BLACK",
        "page": 193,
        "pairs": [("goodness", "white"), ("badness", "black")],
    },
    {
        "statement": "Perception is Reception + Getting is Eating = Perceiving is Eating",
        "page": 197,
        "pairs": [("getting", "eating"), ("perceiving", "eating")],
    },
    {
        "statement": "Learning is Reception + Getting is Eating = Learning is Eating",
        "page": 197,
        "pairs": [("learning", "reception"), ("learning", "eating")],
    },
    {
        "statement": "Responsibilities are Object + Getting is Eating =",
        "page": 197,
        "pairs": [("responsibilities", "object")],
    },
    {
        "statement": "Causes are Parents, Effects are Offspring",
        "page": 205,
        "pairs": [("causes", "parents"), ("effects", "offspring")],
    },
    {
        "statement": "Conditions are Parents, Results are Offspring",
        "page": 206,
        "pairs": [("conditions", "parents"), ("results", "offspring")],
    },
    {
        "statement": "necessary prerequisite FOR CHANGE is SOURCE OF",
        "page": 8,
        "pairs": [("necessary prerequisite for change", "source")],
    },
    {
        "statement": "with HARM is PHYSICAL INJURY",
        "page": 127,
        "pairs": [("harm", "physical injury")],
    },
]


def label_from_id(domain_id: str) -> str:
    small_words = {"a", "an", "and", "are", "as", "for", "in", "is", "of", "the", "to", "with"}
    words = []
    for idx, word in enumerate(domain_id.split()):
        if idx > 0 and word in small_words:
            words.append(word)
        else:
            words.append(word.capitalize())
    return " ".join(words)


def domain_removal_reasons(domain: dict[str, Any]) -> list[str]:
    domain_id = str(domain["id"])
    tokens = [str(token) for token in domain.get("tokens", [])]
    reasons: list[str] = []

    if any(token in {"is", "are"} for token in tokens):
        reasons.append("statement_like_domain")
    if tokens and tokens[0] in BAD_START_TOKENS:
        reasons.append("bad_start_function_word")
    if tokens and tokens[-1] in BAD_END_TOKENS:
        reasons.append("bad_end_function_word")
    if "relative to a" in domain_id or domain_id.endswith("relative to"):
        reasons.append("dangling_relative_phrase")
    if tokens and tokens[-1] == "per":
        reasons.append("truncated_tail_per")

    return reasons


def register_domain(domains_by_id: dict[str, dict[str, Any]], domain_id: str) -> bool:
    if domain_id in domains_by_id:
        return False

    label = label_from_id(domain_id)
    domains_by_id[domain_id] = {
        "id": domain_id,
        "label": label,
        "canonical_name": domain_id,
        "tokens": domain_id.split(),
        "resources": ["stage2_split_master_metaphor_list"],
        "aliases": [label],
    }
    return True


def dedupe_edges(edges: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seen: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []

    for edge in edges:
        key = (str(edge["source"]), str(edge["target"]), str(edge.get("relation", "")))
        if key in seen:
            duplicates.append(edge)
            continue
        seen.add(key)
        deduped.append(edge)

    return deduped, duplicates


def dedupe_mappings(mappings: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seen: set[tuple[str, str]] = set()
    deduped: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []

    for mapping in mappings:
        key = (str(mapping["target"]), str(mapping["source"]))
        if key in seen:
            duplicates.append(mapping)
            continue
        seen.add(key)
        deduped.append(mapping)

    return deduped, duplicates


def split_mapping_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in SPLIT_MAPPINGS:
        for target, source in item["pairs"]:
            records.append(
                {
                    "target": target,
                    "source": source,
                    "target_label": label_from_id(target),
                    "source_label": label_from_id(source),
                    "statement": item["statement"],
                    "page": item["page"],
                    "resource": "stage2_split_master_metaphor_list",
                    "stage2_note": "Recovered from a composite master-metaphor statement.",
                }
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 filter and split noisy external metaphor knowledge.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/knowledge/processed/external_metaphor_knowledge_stage1_repaired.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/knowledge/processed/external_metaphor_knowledge_stage2_filtered.json"),
    )
    parser.add_argument(
        "--runtime-output",
        type=Path,
        default=Path("data/knowledge/processed/external_metaphor_knowledge_stage2_runtime_slim.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/knowledge/processed/external_metaphor_knowledge_stage2_filter_report.json"),
    )
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    before = {
        "domains": len(payload["domains"]),
        "edges": len(payload["edges"]),
        "master_metaphor_mappings": len(payload.get("master_metaphor_mappings", [])),
    }

    domains_by_id = {str(domain["id"]): deepcopy(domain) for domain in payload["domains"]}
    created_domains: list[str] = []
    split_records = split_mapping_records()
    for record in split_records:
        for domain_id in (record["target"], record["source"]):
            if register_domain(domains_by_id, str(domain_id)):
                created_domains.append(str(domain_id))

    removal_reasons = {
        domain_id: domain_removal_reasons(domain)
        for domain_id, domain in domains_by_id.items()
    }
    removed_bad_domain_ids = {
        domain_id for domain_id, reasons in removal_reasons.items() if reasons
    }

    edges_after_domain_filter = [
        deepcopy(edge)
        for edge in payload["edges"]
        if edge["source"] not in removed_bad_domain_ids and edge["target"] not in removed_bad_domain_ids
    ]
    dropped_edges_bad_endpoint = [
        edge
        for edge in payload["edges"]
        if edge["source"] in removed_bad_domain_ids or edge["target"] in removed_bad_domain_ids
    ]

    deduped_edges, duplicate_edges = dedupe_edges(edges_after_domain_filter)
    edge_keys = {(edge["source"], edge["target"], edge.get("relation", "")) for edge in deduped_edges}
    added_split_edges: list[dict[str, Any]] = []
    skipped_existing_split_edges: list[dict[str, Any]] = []
    for record in split_records:
        key = (record["target"], record["source"], "conceptual_mapping")
        if key in edge_keys:
            skipped_existing_split_edges.append(record)
            continue
        edge_keys.add(key)
        edge = {
            "source": record["target"],
            "target": record["source"],
            "relation": "conceptual_mapping",
            "resource": "stage2_split_master_metaphor_list",
            "weight": 1.0,
            "statement": record["statement"],
            "page": record["page"],
        }
        added_split_edges.append(edge)
        deduped_edges.append(edge)

    active_domain_ids = set(domains_by_id) - removed_bad_domain_ids
    degree: dict[str, int] = {domain_id: 0 for domain_id in active_domain_ids}
    for edge in deduped_edges:
        if edge["source"] in degree:
            degree[edge["source"]] += 1
        if edge["target"] in degree:
            degree[edge["target"]] += 1
    removed_orphan_domain_ids = {domain_id for domain_id, count in degree.items() if count == 0}
    removed_domain_ids = removed_bad_domain_ids | removed_orphan_domain_ids

    final_edges = [
        edge
        for edge in deduped_edges
        if edge["source"] not in removed_domain_ids and edge["target"] not in removed_domain_ids
    ]

    mappings_after_domain_filter = [
        deepcopy(mapping)
        for mapping in payload.get("master_metaphor_mappings", [])
        if mapping["source"] not in removed_domain_ids and mapping["target"] not in removed_domain_ids
    ]
    dropped_mappings_bad_endpoint = [
        mapping
        for mapping in payload.get("master_metaphor_mappings", [])
        if mapping["source"] in removed_domain_ids or mapping["target"] in removed_domain_ids
    ]

    deduped_mappings, duplicate_mappings = dedupe_mappings(mappings_after_domain_filter)
    mapping_keys = {(mapping["target"], mapping["source"]) for mapping in deduped_mappings}
    added_split_mappings: list[dict[str, Any]] = []
    skipped_existing_split_mappings: list[dict[str, Any]] = []
    for record in split_records:
        if record["target"] in removed_domain_ids or record["source"] in removed_domain_ids:
            continue
        key = (record["target"], record["source"])
        if key in mapping_keys:
            skipped_existing_split_mappings.append(record)
            continue
        mapping_keys.add(key)
        added_split_mappings.append(record)
        deduped_mappings.append(record)

    final_domains = [
        domain
        for domain_id, domain in sorted(domains_by_id.items())
        if domain_id not in removed_domain_ids
    ]

    final_payload = {
        "metadata": deepcopy(payload.get("metadata", {})),
        "domains": final_domains,
        "edges": final_edges,
        "master_metaphor_mappings": deduped_mappings,
    }
    final_payload["metadata"].update(
        {
            "domain_count": len(final_domains),
            "edge_count": len(final_edges),
            "master_metaphor_mapping_count": len(deduped_mappings),
            "stage2_filter_source_file": str(args.input),
            "stage2_filter_description": (
                "Filtered statement-like or dangling domains, recovered clear composite "
                "master-metaphor statements into domain pairs, deduplicated mappings, "
                "and removed orphan domains."
            ),
            "stage2_created_domain_count": len(created_domains),
            "stage2_removed_domain_count": len(removed_domain_ids),
            "stage2_added_split_mapping_count": len(added_split_mappings),
            "stage2_runtime_slim_file": str(args.runtime_output),
        }
    )

    runtime_payload = {
        "metadata": deepcopy(final_payload["metadata"]),
        "domains": final_domains,
        "edges": final_edges,
    }
    runtime_payload["metadata"]["stage2_runtime_slim_description"] = (
        "Runtime version: master_metaphor_mappings removed because THMN training "
        "uses only domains and edges from the external knowledge file."
    )

    ids = {domain["id"] for domain in final_domains}
    missing_edges = [
        edge for edge in final_edges if edge["source"] not in ids or edge["target"] not in ids
    ]

    report = {
        "source_file": str(args.input),
        "output_file": str(args.output),
        "runtime_output_file": str(args.runtime_output),
        "before": before,
        "after": {
            "domains": len(final_domains),
            "edges": len(final_edges),
            "master_metaphor_mappings": len(deduped_mappings),
            "missing_edge_endpoint_count": len(missing_edges),
        },
        "runtime_uses_master_metaphor_mappings": False,
        "created_domains": sorted(created_domains),
        "removed_domains": [
            {
                "id": domain_id,
                "label": domains_by_id[domain_id]["label"],
                "reasons": removal_reasons.get(domain_id, ["orphan_after_filtering"])
                or ["orphan_after_filtering"],
            }
            for domain_id in sorted(removed_domain_ids)
        ],
        "removed_bad_domain_count": len(removed_bad_domain_ids),
        "removed_orphan_domain_count": len(removed_orphan_domain_ids),
        "dropped_edges_bad_endpoint_count": len(dropped_edges_bad_endpoint),
        "duplicate_edge_count": len(duplicate_edges),
        "added_split_edges_count": len(added_split_edges),
        "skipped_existing_split_edges_count": len(skipped_existing_split_edges),
        "dropped_mappings_bad_endpoint_count": len(dropped_mappings_bad_endpoint),
        "duplicate_mapping_count": len(duplicate_mappings),
        "added_split_mappings_count": len(added_split_mappings),
        "skipped_existing_split_mappings_count": len(skipped_existing_split_mappings),
        "added_split_mappings": added_split_mappings,
        "skipped_existing_split_mappings": skipped_existing_split_mappings,
        "missing_edges": missing_edges,
        "rules": {
            "remove_statement_like_domain": "Domain tokens contain 'is' or 'are'.",
            "remove_bad_boundary_domain": "Domain starts/ends with a dangling function word.",
            "remove_dangling_relative_phrase": "Domain contains an unfinished 'relative to ...' phrase.",
            "remove_truncated_tail_per": "Domain ends with OCR-truncated 'per'.",
            "remove_orphan_domain": "Domain has no remaining edge after filtering and split recovery.",
            "dedupe_mapping": "Keep the first mapping for each (target, source) pair.",
            "dedupe_edge": "Keep the first edge for each (source, target, relation) triple.",
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(final_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.runtime_output.write_text(json.dumps(runtime_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "output_file": str(args.output),
                "runtime_output_file": str(args.runtime_output),
                "report_file": str(args.report),
                "before": before,
                "after": report["after"],
                "created_domain_count": len(created_domains),
                "removed_domain_count": len(removed_domain_ids),
                "added_split_mapping_count": len(added_split_mappings),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
