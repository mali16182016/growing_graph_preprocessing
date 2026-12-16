"""Versioned reports for human and machine review."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from .config import KNOWN_DATASETS
from .inventory import FILE_FIELDS
from .readiness import LEVEL_COLUMNS, REQUIREMENTS


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Non-serializable audit value {type(value).__name__}")


def json_text(document) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False, default=json_value) + "\n"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def csv_text(rows: list[dict], fields: tuple | list) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: " | ".join(map(str, value)) if isinstance(value, list) else value
                         for key, value in row.items()})
    return stream.getvalue()


def audit_label(item: dict) -> str:
    return item["dataset_subset"] or item["dataset_name"]


def escape(value) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def write_inventory(directory: Path, document: dict) -> list[Path]:
    inventory_rows, summaries = [], []
    lines = [
        "# Data inventory", "",
        f"Mode **{document['mode']}**. File counts distinguish physical files from logical entries. "
        "An open or header check records readability. Whole-file verification requires the checksum option.",
        "", "| Dataset | Local directory | Physical files | Logical entries | GiB | Status |",
        "|---|---|---:|---:|---:|---|",
    ]
    for group in document["datasets"]:
        rows = group["files"]
        counts = Counter(row["integrity_status"] for row in rows)
        roles = Counter(row["file_category"] for row in rows)
        readable = Counter(row["readability_status"] for row in rows)
        total = sum(row["file_size_bytes"] or 0 for row in rows)
        summary = {
            "dataset_name": group["dataset_name"], "dataset_subset": group["dataset_subset"],
            "path": group["path"], "file_count": group["physical_file_count"], "logical_entry_count": len(rows),
            "total_size_bytes": total, "readable_file_count": readable["PRESENT"],
            "unreadable_file_count": readable["UNREADABLE"], "dependency_missing_count": readable["DEPENDENCY_MISSING"],
            "empty_file_count": counts["EMPTY"], "incomplete_file_count": counts["INCOMPLETE"],
            "integrity_failed_count": counts["FAILED"] + counts["CHECKSUM_MISMATCH"],
            "metadata_availability": roles["metadata"] > 0, "documentation_availability": roles["documentation"] > 0,
            "inventory_status": group["status"],
        }
        summaries.append(summary)
        inventory_rows.extend(rows)
        lines.append(f"| {audit_label(group)} | `{escape(group['path'])}` | {summary['file_count']} | "
                     f"{len(rows)} | {total / 2**30:.3f} | {group['status']} |")
    for group, summary in zip(document["datasets"], summaries):
        lines.extend(("", f"## {audit_label(group)}", ""))
        rows = group["files"]
        metadata = [r["relative_path"] for r in rows if r["file_category"] in {"metadata", "documentation", "provenance"}]
        categories = Counter(r["file_category"] for r in rows)
        formats = Counter(r["file_extension"] or "(none)" for r in rows)
        key_paths = [p for p in group["profiles"] if p.endswith((".gdb", "/catalog.json", "LD2011_2014.txt",
                                                                "deduplicated.csv", "Tariffs.xlsx"))]
        markers = [r["relative_path"] for r in rows if r["integrity_status"] in {"EMPTY", "INCOMPLETE", "FAILED", "CHECKSUM_MISMATCH"}]
        lines.extend((
            f"- Formats {escape(dict(formats.most_common(10)))}",
            f"- File roles {escape(dict(categories))}",
            f"- Key profiled inputs {', '.join(key_paths[:10]) or 'none'}",
            f"- Metadata and provenance examples {', '.join(metadata[:8]) or 'none in scope'}",
            f"- Integrity exceptions {len(markers)}. Examples {', '.join(markers[:7]) or 'none'}",
            f"- Dependency-limited entries {summary['dependency_missing_count']}",
        ))
        for warning in group["warnings"][:8]:
            lines.append(f"- Scope warning {escape(warning)}")
    outputs = {
        "file_inventory.csv": csv_text(inventory_rows, (*FILE_FIELDS, "physical_members")),
        "dataset_inventory.json": json_text(document),
        "dataset_inventory_summary.csv": csv_text(summaries, tuple(summaries[0])),
        "inventory_report.md": "\n".join(lines) + "\n",
    }
    for filename, text in outputs.items():
        atomic_write(directory / filename, text)
    return [directory / name for name in outputs]


IDENTITY = ("dataset_name", "dataset_subset")
MATRIX_FIELDS = (*IDENTITY, "requirement_id", "requirement_category", "requirement_item",
                 "necessity", "status", "evidence_path", "evidence_detail", "verification_method", "notes")
READINESS_FIELDS = (*IDENTITY, *LEVEL_COLUMNS, "growth_evidence_type", "node_identity_status",
                    "observation_mask_status", "lifecycle_information_status", "structural_prior_status",
                    "leakage_risk_status", "major_limitations", "recommended_next_action")
GAP_FIELDS = (*IDENTITY, "gap_id", "gap_category", "missing_or_unverified_item", "evidence",
              "research_impact", "priority", "recommended_action", "requires_additional_download",
              "derivable_from_existing_data")
COMPARISON_FIELDS = (
    *READINESS_FIELDS, "temporal_information_availability", "historical_heterogeneity_evidence",
    "physical_structural_prior", "data_driven_graph_construction_feasibility",
    "inductive_forecasting_feasibility", "continuous_growing_graph_forecasting_feasibility",
)


def report_dataset(result: dict) -> list[str]:
    lines = [
        f"Audited location `{result['path']}`.", "",
        f"Growth evidence **{result['growth_evidence_type']}**. Leakage risk **{result['leakage_risk_status']}**.", "",
        "| Level | Judgment | Evidence summary |", "|---|---|---|",
    ]
    for column, title in zip(LEVEL_COLUMNS, ("Multivariate forecasting", "Graph learning", "Growing graph forecasting")):
        lines.append(f"| {title} | {result[column]} | {escape(result['findings'][column])} |")
    lines.extend(("", "### Requirements", "", "| Requirement | Status | Evidence |", "|---|---|---|"))
    for key, entry in result["requirements"].items():
        paths = "<br>".join(escape(path) for path in entry["paths"][:5])
        lines.append(f"| {key} {REQUIREMENTS[key][0]} | {entry['status']} | {escape(entry['detail'])}<br>{paths} |")
    lines.extend(("", "### Limitations and gaps", ""))
    for value in result["major_limitations"]:
        lines.append(f"- {value}")
    for entry in result["gaps"]:
        lines.append(f"- Category {entry['gap_category']}. {entry['missing_or_unverified_item']}. {entry['recommended_action']}")
    for error in (*result["errors"], *result["warnings"][:8]):
        lines.append(f"- Execution evidence {error}")
    lines.extend(("", f"History evidence. {result['history_evidence']}", "",
                  f"Recommended next action. {result['recommended_next_action']}", ""))
    return lines


def write_readiness(directory: Path, document: dict) -> list[Path]:
    results = document["datasets"]
    matrix, gaps, comparison = [], [], []
    outputs = {}
    lines = [
        "# Graph learning readiness audit", "",
        "History-conditioned transfer utility requires time-aligned observations, stable node identities "
        "and distinguishable entry and missingness. This audit describes data evidence for multi-step "
        "forecasting and old-node performance retention.", "",
        f"Mode **{document['mode']}**. The methodology combines directory and format checks with "
        "adapter-specific evidence. Sampling scope is recorded in the detailed JSON. Annual catalogs, "
        "observed archive entry and simulated growth have different interpretations.", "",
        "| Dataset | Multivariate forecasting | Graph learning | Growing graph forecasting | Growth evidence |",
        "|---|---|---|---|---|",
    ]
    for result in results:
        key = audit_label(result)
        lines.append(f"| {key} | " + " | ".join(result[field] for field in LEVEL_COLUMNS) +
                     f" | {result['growth_evidence_type']} |")
        identity = {field: result[field] for field in IDENTITY}
        for requirement_id, content in result["requirements"].items():
            group, requirement, necessity = REQUIREMENTS[requirement_id]
            matrix.append({
                **identity, "requirement_id": requirement_id, "requirement_category": group,
                "requirement_item": requirement, "necessity": necessity, "status": content["status"],
                "evidence_path": content["paths"], "evidence_detail": content["detail"],
                "verification_method": content["method"], "notes": result["protocols"].get("evidence_scope", ""),
            })
        for i, entry in enumerate(result["gaps"], 1):
            gaps.append({**identity, "gap_id": f"{key}-{i:02d}", **entry})
        comparison.append({
            **result, "temporal_information_availability": result["requirements"]["D3"]["status"],
            "historical_heterogeneity_evidence": result["history_evidence"],
            "physical_structural_prior": result["requirements"]["D6"]["detail"],
            "data_driven_graph_construction_feasibility": result["graph_learning_readiness"],
            "inductive_forecasting_feasibility": result["protocols"].get("inductive", "NOT_EVALUATED"),
            "continuous_growing_graph_forecasting_feasibility": result["protocols"].get("continuous", "NOT_EVALUATED"),
        })
        body = report_dataset(result)
        outputs[f"{key}_readiness.md"] = "\n".join([f"# {key} readiness", "", *body])
        lines.extend(("", f"## {key}", "", *body))
    outputs.update({
        "data_requirements_matrix.csv": csv_text(matrix, MATRIX_FIELDS),
        "graph_learning_readiness.csv": csv_text(results, READINESS_FIELDS),
        "data_gap_analysis.csv": csv_text(gaps, GAP_FIELDS),
        "dataset_comparison.csv": csv_text(comparison, COMPARISON_FIELDS),
        "readiness_report.md": "\n".join(lines),
        "readiness_evidence.json": json_text(document),
    })
    for filename, text in outputs.items():
        atomic_write(directory / filename, text)
    # A narrower rerun replaces this stage's reports for the previous selection.
    stale_reports = {f"{key}_readiness.md" for key in KNOWN_DATASETS} - outputs.keys()
    for filename in stale_reports:
        (directory / filename).unlink(missing_ok=True)
    return [directory / name for name in outputs]
