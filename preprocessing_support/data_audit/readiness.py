"""Evidence-to-status rules shared by all dataset adapters."""

from __future__ import annotations

import re
from pathlib import Path

from .adapters import gap, inspect_dataset, item
from .config import Target


REQUIREMENTS = {
    "D1": ("Time Series Observations", "Numeric forecast observations", "required"),
    "D2": ("Node Identity", "Persistent identifiable nodes", "required"),
    "D3": ("Temporal Information and Observation Status", "Time axis and valid observation semantics", "required"),
    "D4": ("Node Lifecycle Information", "Entry, gaps, exit, return and history accumulation", "required for growing graphs"),
    "D5": ("Static Node Attributes", "Static covariates or engineering metadata", "optional"),
    "D6": ("Structural Priors", "Graph structure or evidence for candidate relationships", "physical topology optional"),
    "D7": ("Provenance and Documentation", "Data source, version, license and local acquisition evidence", "research reproducibility"),
}
LEVEL_COLUMNS = (
    "mts_forecasting_readiness", "graph_learning_readiness", "growing_graph_forecasting_readiness",
)


def decide_levels(requirements: dict, result: dict, missing: bool = False) -> dict[str, str]:
    if missing:
        return dict.fromkeys(LEVEL_COLUMNS, "NOT_EVALUATED")
    basic = [requirements[key]["status"] for key in ("D1", "D2", "D3")]
    if "MISSING" in basic:
        mts = "NOT_READY"
    elif any(status in {"UNVERIFIED", "UNREADABLE", "DEPENDENCY_MISSING"} for status in basic):
        mts = "INSUFFICIENT_EVIDENCE"
    elif all(status == "PRESENT" for status in basic):
        mts = "READY"
    else:
        mts = "CONDITIONALLY_READY"
    graph = mts
    if graph == "READY" and requirements["D6"]["status"] in {"PARTIAL", "UNVERIFIED", "DEPENDENCY_MISSING"}:
        graph = "CONDITIONALLY_READY"
    growing = mts
    if mts in {"READY", "CONDITIONALLY_READY"}:
        growing = (
            "INSUFFICIENT_EVIDENCE"
            if result.get("growth", "UNVERIFIED") == "UNVERIFIED"
            or requirements["D4"]["status"] in {"MISSING", "UNVERIFIED"}
            else "CONDITIONALLY_READY"
        )
    return dict(zip(LEVEL_COLUMNS, (mts, graph, growing)))


def observed_history_evidence(facts: dict) -> str:
    if facts.get("annual_catalogs"):
        return "Annual cohort changes verified; continuous effective histories require observation masks."
    distribution = facts.get("valid_history_per_node")
    if distribution is None:
        return "UNVERIFIED"
    return f"Observed history min/median/max {distribution['min']:g}/{distribution['median']:g}/{distribution['max']:g} ({facts.get('scope', 'checked scope')})"


def declared_documentation(documents: list[str]) -> list[dict]:
    """Keep bounded local declarations with their evidence files."""
    results = []
    for name in documents[:12]:
        path = Path(name)
        if path.suffix.lower() not in {".md", ".txt", ""}:
            continue
        try:
            with path.open(encoding="utf-8-sig", errors="replace") as handle:
                prefix = handle.read(64 * 1024)
        except OSError:
            continue
        hits = {}
        for label, pattern in {
            "license": r"(?im)^(?:\*\*)?licen[cs]e(?:\*\*)?\s*[:=]\s*(.{1,220})$",
            "version": r"(?im)(?:release|version)\s*(?:[:=]\s*)?`([A-Za-z0-9_.-]{2,100})`",
            "doi": r"(?i)https?://doi\.org/(10\.\d{4,9}/[\w.()/-]+)",
        }.items():
            if match := re.search(pattern, prefix):
                hits[label] = match.group(1).strip()
        if hits:
            results.append({"path": name, **hits})
    return results


def audit_target(target: Target, inventory: dict, settings: dict) -> dict:
    missing = inventory["status"] == "DATASET_NOT_FOUND"
    if missing:
        result = {
            "requirements": {}, "growth": "UNVERIFIED", "limitations": ["Configured dataset directory was not found."],
            "action": "Verify the configured local location.",
            "gaps": [gap("A", "Local dataset unavailable", "The dataset could not be assessed",
                         "Confirm the path or locate an acquired copy.", download=None)],
        }
    else:
        try:
            result = inspect_dataset(target, inventory, settings)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            environment = isinstance(exc, (OSError, ImportError))
            status = "DEPENDENCY_MISSING" if isinstance(exc, ImportError) else "UNREADABLE"
            result = {
                "requirements": {"D1": item(status, [target.root], message)},
                "growth": "UNVERIFIED", "limitations": ["Dataset adapter could not complete its checks."],
                "action": "Review the adapter error and input evidence.",
                "gaps": [gap("E" if environment else "B", "Adapter input verification", "Readiness remains unresolved",
                             "Inspect the failing dependency, file or schema.", download=None)],
                "errors": [message],
            }
    requirements = {
        key: result["requirements"].get(key, item("DATASET_NOT_FOUND" if missing else "UNVERIFIED"))
        for key in REQUIREMENTS
    }
    local_docs = [str(target.root / row["relative_path"]) for row in inventory["files"]
                  if row["file_category"] == "documentation" and row["readability_status"] == "PRESENT"]
    provenance = [str(target.root / row["relative_path"]) for row in inventory["files"]
                  if row["file_category"] == "provenance" and row["readability_status"] == "PRESENT"]
    sources = [value for value in [target.source, *(p.get("source") for p in inventory.get("manifest_entries", {}).values())]
               if value]
    license_docs = [p for p in local_docs if any(name in Path(p).name.lower() for name in ("license", "licence"))]
    provenance_ok = bool(sources and local_docs and (provenance or inventory["acquisition_evidence"]))
    declarations = declared_documentation(sorted(
        local_docs, key=lambda name: (not any(word in Path(name).name.lower() for word in ("readme", "license", "citation")), name),
    ))
    if not missing:
        requirements["D7"] = item(
            "PRESENT" if provenance_ok else ("PARTIAL" if local_docs or sources or provenance else "MISSING"),
            [*local_docs[:4], *provenance[:4], *inventory["acquisition_evidence"], *sorted(set(sources))[:4]],
            f"Documentation={len(local_docs)}, named license documents={len(license_docs)}, "
            f"local provenance files={len(provenance)}. Unpublished version or access-rights claims remain unverified.",
        )
        if not provenance_ok:
            result.setdefault("gaps", []).append(
                gap("B", "Source, release or use-rights documentation",
                    "Limits reproducibility and publication claims", "Confirm source version, license and acquisition trail.")
            )
    levels = decide_levels(requirements, result, missing)
    limitations = result.get("limitations", [])
    facts = {**result.get("facts", {}), "provenance": {
        "source_urls": sorted(set(sources)),
        "documentation_examples": local_docs[:12],
        "version_license_and_doi_declarations": declarations,
    }}
    protocols = result.get("protocols", {})
    detail = {
        "mts_forecasting_readiness": requirements["D1"]["detail"] + " " + requirements["D3"]["detail"],
        "graph_learning_readiness": requirements["D2"]["detail"] + " " + requirements["D6"]["detail"],
        "growing_graph_forecasting_readiness": requirements["D4"]["detail"],
    }
    risk = "UNVERIFIED" if missing or result.get("errors") else (
        "HIGH_RISK_IN_FULL_YEAR_FILLED_DATA" if facts.get("documented_full_year_backfill") else "PROTOCOL_DEPENDENT"
    )
    action = result.get("action", "Collect direct evidence for the unresolved requirements.")
    for entry in result.get("gaps", []):
        entry.setdefault("evidence", " | ".join(requirements["D4"]["paths"] or requirements["D1"]["paths"])
                         or str(target.root))
    return {
        "dataset_name": target.name, "dataset_subset": target.subset, "key": target.key,
        "path": str(target.root), "inventory_status": inventory["status"], **levels,
        "growth_evidence_type": result.get("growth", "UNVERIFIED"),
        "node_identity_status": requirements["D2"]["status"],
        "observation_mask_status": (
            "EXPLICIT_FOR_CORRECTED_CACHE" if facts.get("cache_tasks_passing_mask_order_and_bounds_checks")
            else "DERIVABLE_FROM_NUMERIC_AND_QUALITY_FIELDS" if requirements["D3"]["status"] in {"PRESENT", "PARTIAL"}
            else requirements["D3"]["status"]
        ),
        "lifecycle_information_status": requirements["D4"]["status"],
        "structural_prior_status": requirements["D6"]["status"],
        "leakage_risk_status": risk, "major_limitations": limitations,
        "recommended_next_action": action, "requirements": requirements, "findings": detail,
        "history_evidence": observed_history_evidence(facts), "facts": facts,
        "protocols": protocols if levels["mts_forecasting_readiness"] in {"READY", "CONDITIONALLY_READY"} else {},
        "gaps": result.get("gaps", []), "errors": result.get("errors", []),
        "warnings": result.get("warnings", []),
    }
