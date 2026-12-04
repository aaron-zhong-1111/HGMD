from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any


def build_unique_adjacency(edges: list[dict[str, Any]]) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        source = str(edge["source"])
        target = str(edge["target"])
        if source == target:
            continue
        adjacency[source].add(target)
        adjacency[target].add(source)
    return adjacency


def graph_degree_summary(adjacency: dict[str, set[str]]) -> dict[str, float | int]:
    degrees = sorted(len(neighbors) for neighbors in adjacency.values())
    if not degrees:
        return {"min": 0, "median": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0, "mean": 0.0}

    def percentile(q: float) -> int:
        index = min(len(degrees) - 1, int(q * (len(degrees) - 1)))
        return degrees[index]

    return {
        "min": degrees[0],
        "median": percentile(0.50),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": degrees[-1],
        "mean": sum(degrees) / len(degrees),
    }


def edge_dedupe_key(edge: dict[str, Any]) -> tuple[Any, ...]:
    relation = str(edge.get("relation", ""))
    source = str(edge["source"])
    target = str(edge["target"])
    if relation == "domain_association":
        return ("undirected", relation, tuple(sorted((source, target))))
    return ("directed", relation, source, target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-3 graph-prune external metaphor knowledge.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/knowledge/processed/external_metaphor_knowledge_stage2_filtered.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/knowledge/processed/external_metaphor_knowledge_stage3_graph_pruned.json"),
    )
    parser.add_argument(
        "--runtime-output",
        type=Path,
        default=Path("data/knowledge/processed/external_metaphor_knowledge_stage3_runtime_slim.json"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/knowledge/processed/external_metaphor_knowledge_stage3_graph_prune_report.json"),
    )
    parser.add_argument(
        "--hub-degree-threshold",
        type=int,
        default=30,
        help="Prune mapping_metaphor domain-association edges where both endpoints have at least this degree.",
    )
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    domains = deepcopy(payload["domains"])
    edges = deepcopy(payload["edges"])
    mappings = deepcopy(payload.get("master_metaphor_mappings", []))

    before = {
        "domains": len(domains),
        "edges": len(edges),
        "master_metaphor_mappings": len(mappings),
    }

    initial_adjacency = build_unique_adjacency(edges)
    degree_summary_before = graph_degree_summary(initial_adjacency)
    hubs = {
        domain_id
        for domain_id, neighbors in initial_adjacency.items()
        if len(neighbors) >= args.hub_degree_threshold
    }

    removed_self_edges: list[dict[str, Any]] = []
    removed_duplicate_association_edges: list[dict[str, Any]] = []
    removed_hub_hub_edges: list[dict[str, Any]] = []
    kept_edges: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()

    for edge in edges:
        source = str(edge["source"])
        target = str(edge["target"])
        if source == target:
            removed_self_edges.append(edge)
            continue

        key = edge_dedupe_key(edge)
        if key in seen_keys:
            removed_duplicate_association_edges.append(edge)
            continue
        seen_keys.add(key)

        is_mapping_hub_edge = (
            edge.get("resource") == "mapping_metaphor"
            and edge.get("relation") == "domain_association"
            and source in hubs
            and target in hubs
        )
        if is_mapping_hub_edge:
            removed_hub_hub_edges.append(edge)
            continue

        kept_edges.append(edge)

    ids = {domain["id"] for domain in domains}
    final_adjacency = build_unique_adjacency(kept_edges)
    missing_edges = [
        edge for edge in kept_edges if edge["source"] not in ids or edge["target"] not in ids
    ]
    orphan_domains = sorted(domain_id for domain_id in ids if domain_id not in final_adjacency)

    final_payload = {
        "metadata": deepcopy(payload.get("metadata", {})),
        "domains": domains,
        "edges": kept_edges,
        "master_metaphor_mappings": mappings,
    }
    final_payload["metadata"].update(
        {
            "domain_count": len(domains),
            "edge_count": len(kept_edges),
            "master_metaphor_mapping_count": len(mappings),
            "stage3_graph_prune_source_file": str(args.input),
            "stage3_graph_prune_description": (
                "Removed self-loops, collapsed undirected duplicate domain_association "
                "edges, and pruned mapping_metaphor hub-hub domain_association edges. "
                "Explicit master_metaphor_list conceptual mappings were kept."
            ),
            "stage3_hub_degree_threshold": args.hub_degree_threshold,
            "stage3_hub_count": len(hubs),
            "stage3_removed_self_edge_count": len(removed_self_edges),
            "stage3_removed_duplicate_association_edge_count": len(removed_duplicate_association_edges),
            "stage3_removed_hub_hub_edge_count": len(removed_hub_hub_edges),
            "stage3_runtime_slim_file": str(args.runtime_output),
        }
    )

    runtime_payload = {
        "metadata": deepcopy(final_payload["metadata"]),
        "domains": domains,
        "edges": kept_edges,
    }
    runtime_payload["metadata"]["stage3_runtime_slim_description"] = (
        "Runtime version: master_metaphor_mappings removed because THMN training "
        "uses only domains and edges from the external knowledge file."
    )

    final_degrees = {domain_id: len(neighbors) for domain_id, neighbors in final_adjacency.items()}
    edge_resource_counts = Counter(edge.get("resource", "") for edge in kept_edges)
    edge_relation_counts = Counter(edge.get("relation", "") for edge in kept_edges)
    report = {
        "source_file": str(args.input),
        "output_file": str(args.output),
        "runtime_output_file": str(args.runtime_output),
        "before": before,
        "after": {
            "domains": len(domains),
            "edges": len(kept_edges),
            "master_metaphor_mappings": len(mappings),
            "missing_edge_endpoint_count": len(missing_edges),
            "orphan_domain_count": len(orphan_domains),
        },
        "hub_degree_threshold": args.hub_degree_threshold,
        "degree_summary_before": degree_summary_before,
        "degree_summary_after": graph_degree_summary(final_adjacency),
        "hubs": [
            {
                "id": domain_id,
                "degree_before": len(initial_adjacency[domain_id]),
                "degree_after": final_degrees.get(domain_id, 0),
            }
            for domain_id in sorted(hubs, key=lambda item: (-len(initial_adjacency[item]), item))
        ],
        "edge_resource_counts_after": dict(edge_resource_counts),
        "edge_relation_counts_after": dict(edge_relation_counts),
        "removed_self_edge_count": len(removed_self_edges),
        "removed_duplicate_association_edge_count": len(removed_duplicate_association_edges),
        "removed_hub_hub_edge_count": len(removed_hub_hub_edges),
        "removed_self_edges": removed_self_edges,
        "removed_duplicate_association_edges_sample": removed_duplicate_association_edges[:50],
        "removed_hub_hub_edges_sample": removed_hub_hub_edges[:100],
        "orphan_domains": orphan_domains,
        "missing_edges": missing_edges,
        "rules": {
            "self_loop": "Remove edges whose source and target are identical.",
            "undirected_domain_association_dedupe": (
                "For relation=domain_association, keep one edge per unordered domain pair "
                "because THMN builds an undirected adjacency from external knowledge."
            ),
            "hub_hub_pruning": (
                "For mapping_metaphor domain_association only, remove edges where both endpoints "
                "are hubs under the chosen unique-degree threshold. Domain nodes are retained."
            ),
            "conceptual_mapping_preserved": (
                "master_metaphor_list and stage2_split_master_metaphor_list conceptual mappings "
                "are preserved because they encode explicit source-target metaphor relations."
            ),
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
                "hub_degree_threshold": args.hub_degree_threshold,
                "hub_count": len(hubs),
                "removed_self_edge_count": len(removed_self_edges),
                "removed_duplicate_association_edge_count": len(removed_duplicate_association_edges),
                "removed_hub_hub_edge_count": len(removed_hub_hub_edges),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
