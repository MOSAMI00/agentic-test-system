"""
Run artifact exporter and Markdown report generator.
Persists runnable test candidates and run-scoped execution summary reports under:
<repository-root>/.agentic_test/runs/<run_id>/
├── candidates/
│   └── test_<target>_<candidate-id>.py
└── report.md
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

from agentic_test.core.models import (
    ExecutionEvidence,
    FailureCategory,
    FailureDiagnosis,
    TestCandidate,
    ValidationStatus,
)
from agentic_test.core.redaction import mask_secrets
from agentic_test.core.staging import format_candidate_artifact
from agentic_test.core.state import WorkflowState


ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _validate_run_id(run_id: str) -> str:
    """Validates run_id as a single safe path segment without traversal."""
    if not run_id or not _SAFE_RUN_ID_RE.match(run_id) or ".." in run_id:
        raise ValueError(f"Invalid run_id for artifact export: {run_id!r}")
    return run_id


def _assert_contained_no_symlink(target: Path, base_dir: Path) -> Path:
    """Ensures no unresolved component inside base_dir is a symlink and target resolves within base_dir."""
    base_resolved = base_dir.resolve()
    curr = target
    while True:
        if os.path.islink(curr):
            raise ValueError(f"Refusing artifact export through symlink containment boundary: {curr}")
        if curr == base_dir:
            break
        if curr.parent == curr:
            break
        curr = curr.parent
    resolved = target.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Artifact path escapes containment boundary: {target}") from exc
    return resolved


def _escape_md_cell(text: Optional[str]) -> str:
    """Sanitizes dynamic text for safe Markdown table rendering."""
    if not text:
        return "-"
    cleaned = mask_secrets(strip_ansi(text))
    cleaned = cleaned.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    cleaned = cleaned.replace("|", "\\|")
    return cleaned


def _fence_for_text(text: str) -> str:
    """Returns a backtick fence strictly longer than any backtick run inside text."""
    runs = [len(m.group(0)) for m in re.finditer(r"`+", text)]
    length = max(3, (max(runs) + 1) if runs else 3)
    return "`" * length


def _is_timed_out(ev: ExecutionEvidence) -> bool:
    """Unified timeout predicate covering both timed_out flag and exit_code 124."""
    return bool(ev.timed_out or ev.exit_code == 124)


def strip_ansi(text: Optional[str]) -> str:
    """Strips terminal ANSI color and styling escape sequences from text."""
    if not text:
        return ""
    return ANSI_ESCAPE_RE.sub("", text)


def sanitize_identifier(name: str) -> str:
    """Sanitizes qualified symbol names into safe filesystem string identifiers."""
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned.strip("_")


def export_run_artifacts(state: WorkflowState) -> Optional[Path]:
    """
    Exports all generated candidate test files and a comprehensive run summary report.
    Returns the path to the created run directory, or None if repo_path is invalid.
    """
    if not state.repo_path:
        return None

    try:
        repo_root = Path(state.repo_path).resolve()
        if not repo_root.exists() or not repo_root.is_dir():
            return None
    except Exception:
        return None

    run_id = _validate_run_id(state.run_id)
    agentic_root = repo_root / ".agentic_test"
    runs_root = agentic_root / "runs"
    run_dir = runs_root / run_id
    _assert_contained_no_symlink(run_dir, runs_root)
    candidates_dir = run_dir / "candidates"
    quarantine_dir = run_dir / "quarantine"

    # 1. Export candidate files based on validation status
    # Passed candidates go to candidates/ with test_*.py
    # Quarantined / rejected candidates with code go to quarantine/ with quarantined_*.py.txt
    passed_files: List[Tuple[str, Path, TestCandidate]] = []
    quarantined_files: List[Tuple[str, Path, TestCandidate]] = []

    for candidate in state.candidates:
        if candidate.candidate_code and candidate.candidate_code.strip():
            clean_target = sanitize_identifier(candidate.target_symbol_name)
            clean_cand_id = sanitize_identifier(candidate.candidate_id) or "candidate"
            if candidate.candidate_id and all(ch.isalnum() or ch in "_-" for ch in candidate.candidate_id):
                cand_part = candidate.candidate_id
            else:
                cand_part = clean_cand_id
            file_content = _assemble_candidate_file(candidate, run_id)

            if candidate.validation_status == ValidationStatus.PASSED:
                _assert_contained_no_symlink(candidates_dir, runs_root)
                candidates_dir.mkdir(parents=True, exist_ok=True)
                file_name = f"test_{clean_target}_{cand_part}.py"
                file_path = candidates_dir / file_name
                _assert_contained_no_symlink(file_path, runs_root)
                file_path.write_text(file_content, encoding="utf-8")
                passed_files.append((f"candidates/{file_name}", file_path, candidate))
            else:
                _assert_contained_no_symlink(quarantine_dir, runs_root)
                quarantine_dir.mkdir(parents=True, exist_ok=True)
                file_name = f"quarantined_{clean_target}_{cand_part}.py.txt"
                file_path = quarantine_dir / file_name
                _assert_contained_no_symlink(file_path, runs_root)
                file_path.write_text(file_content, encoding="utf-8")
                quarantined_files.append((f"quarantine/{file_name}", file_path, candidate))

    # 2. Generate and write report.md
    report_path = run_dir / "report.md"
    _assert_contained_no_symlink(report_path, runs_root)
    report_content = _generate_report_markdown(state, passed_files, quarantined_files)
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_content, encoding="utf-8")

    return run_dir


def _assemble_candidate_file(candidate: TestCandidate, run_id: str) -> str:
    """Assembles Python test or quarantined artifact file with metadata docstring, imports, and test code."""
    header = [
        '"""',
        "Auto-generated unit test candidate by Agentic Test Generation System.",
        f"Run ID:            {mask_secrets(strip_ansi(run_id))}",
        f"Candidate ID:      {mask_secrets(strip_ansi(candidate.candidate_id))}",
        f"Target Symbol:     {mask_secrets(strip_ansi(candidate.target_symbol_name))}",
        f"Validation Status: {candidate.validation_status.value}",
    ]
    if candidate.quarantine_reason:
        header.append(f"Quarantine Reason: {mask_secrets(strip_ansi(candidate.quarantine_reason))}")
    if candidate.validation_status != ValidationStatus.PASSED:
        header.append("WARNING: This candidate was quarantined/rejected from execution.")
        header.append("Saved as a non-executable artifact (.py.txt) for manual audit only.")
    header.append('"""\n')

    if candidate.validation_status == ValidationStatus.PASSED:
        body = format_candidate_artifact(candidate)
        return "\n".join(header) + "\n" + body

    parts = ["\n".join(header)]

    if candidate.imports:
        parts.append("\n".join(candidate.imports) + "\n")

    parts.append(candidate.candidate_code.strip() + "\n")
    return "\n".join(parts)


def _format_evidence_snippet(title: str, ev: ExecutionEvidence) -> List[str]:
    """Formats traceback, stderr, or stdout code fence snippets for a failed execution evidence."""
    to_str = " (TIMED OUT)" if _is_timed_out(ev) else ""
    snippet_lines = [
        f"#### {mask_secrets(strip_ansi(title))} (Exit Code: `{ev.exit_code}`{to_str}, Duration: `{ev.duration_sec:.2f}s`)",
        "",
    ]
    body = ""
    if ev.traceback:
        body = mask_secrets(strip_ansi(ev.traceback)).strip()
    elif ev.stderr:
        body = mask_secrets(strip_ansi(ev.stderr)).strip()
    elif ev.stdout:
        body = mask_secrets(strip_ansi(ev.stdout)).strip()[:1000]
    if body:
        fence = _fence_for_text(body)
        snippet_lines.extend([
            f"{fence}text",
            body,
            fence,
            "",
        ])
    return snippet_lines


def _generate_report_markdown(
    state: WorkflowState,
    passed_files: List[Tuple[str, Path, TestCandidate]],

    quarantined_files: List[Tuple[str, Path, TestCandidate]],
) -> str:
    """Generates the run execution summary Markdown report."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    ev_map: Dict[str, ExecutionEvidence] = {
        ev.candidate_id: ev for ev in state.evidences if ev.candidate_id
    }
    all_exported = passed_files + quarantined_files
    file_link_by_cand = {cand.candidate_id: rel_link for rel_link, _, cand in all_exported}
    passed_candidates = [c for c in state.candidates if c.validation_status == ValidationStatus.PASSED]

    lines = [
        f"# Execution Report: `{state.run_id}`",
        "",
        f"- **Generated At**: {now_str}",
        f"- **Repository**: `{state.repo_path}`",
        f"- **Final Status**: `{state.final_status}`",
        f"- **Selected Route**: `{state.plan.route.value if state.plan else 'NONE'}`",
        "",
        "---",
        "",
        "## 1. Executive Summary",
        "",
        "| Property | Value |",
        "| :--- | :--- |",
        f"| **Final Status** | `{state.final_status}` |",
        f"| **Selected Route** | `{state.plan.route.value if state.plan else 'NONE'}` |",
        f"| **Target Symbols** | {len(state.plan.target_symbols) if state.plan else 0} |",
        f"| **Total Candidates** | {len(state.candidates)} |",
        f"| **Passed (Validated) Candidates** | {len(passed_candidates)} |",
        f"| **Exported Executable Tests** | {len(passed_files)} |",
        f"| **Quarantined Review Artifacts** | {len(quarantined_files)} |",
        f"| **Execution Evidences** | {len(state.evidences)} |",
        f"| **Failure Diagnoses** | {len(state.diagnoses)} |",
        "",
        "---",
        "",
        "## 2. Exported Test Candidate Files",
        "",
        "### Validated & Executable Tests (`candidates/`)",
        "",
    ]

    # 2. Exported Candidates List (Placed immediately after Executive Summary)
    if passed_files:
        lines.append("The following test files passed all validation gates and are runnable:")
        for rel_link, fp, c in passed_files:
            ev = ev_map.get(c.candidate_id)
            status_parts = []
            if ev is not None:
                status_parts.append(f"Exit Code: `{ev.exit_code}`")
                status_parts.append(f"Duration: `{ev.duration_sec:.2f}s`")
                if _is_timed_out(ev):
                    status_parts.append("**TIMED OUT**")
            else:
                status_parts.append("Status: " + c.validation_status.value)
            status_desc = ", ".join(status_parts)
            lines.append(f"- [`{rel_link}`](./{rel_link}) — Target: `{c.target_symbol_name}` ({status_desc})")
    else:
        lines.append("No executable test candidate files passed validation for this run.")
    lines.append("")

    lines.extend([
        "### Quarantined Artifacts for Review (`quarantine/`)",
        "",
    ])
    if quarantined_files:
        lines.append(
            "The following candidate files were rejected during generation or validation gates and are preserved for audit with a non-executable `.py.txt` extension to prevent accidental test collection:"
        )
        for rel_link, fp, c in quarantined_files:
            reason = mask_secrets(strip_ansi(c.quarantine_reason)) if c.quarantine_reason else "Validation rejected"
            lines.append(f"- [`{rel_link}`](./{rel_link}) — Target: `{c.target_symbol_name}` (Status: `{c.validation_status.value}`, Reason: {reason})")
    else:
        lines.append("No candidate files were quarantined.")
    lines.append("")

    # 3. Process Errors & Diagnostics Alerts
    lines.extend([
        "---",
        "",
        "## 3. Process Errors & Diagnostics Alerts",
        "",
    ])

    errors_found = False

    # A. Global error message
    if state.error_message:
        errors_found = True
        lines.extend([
            "> [!CAUTION]",
            f"> **Pipeline Execution Error**: {mask_secrets(strip_ansi(state.error_message))}",
            "",
        ])

    # B. Static syntax errors from repository analysis
    if state.snapshot and state.snapshot.syntax_errors:
        errors_found = True
        lines.extend([
            "> [!WARNING]",
            "> **Source Syntax Errors Detected in Target Repository**:",
        ])
        for err in state.snapshot.syntax_errors:
            lines.append(f"> - `{mask_secrets(strip_ansi(err))}`")
        lines.append("")

    # C. Application Defect Alert (Critical)
    app_bugs = [d for d in state.diagnoses if d.canonical_category == FailureCategory.APPLICATION_BUG or d.is_application_bug]
    if app_bugs:
        errors_found = True
        lines.extend([
            "> [!CAUTION]",
            "> ### CRITICAL: APPLICATION DEFECT DETECTED",
            "> The triage subsystem classified genuine defect(s) in application source code. Automatic test mutation is prohibited.",
            "",
        ])
        for bug in app_bugs:
            lines.append(f"> - **Diagnosis `{bug.diagnosis_id}`** (Evidence `{bug.evidence_id}`): {mask_secrets(strip_ansi(bug.explanation))}")
        lines.append("")

    # D. Generation & Validation Failures
    quarantined_cands = [c for c in state.candidates if c.validation_status != ValidationStatus.PASSED]
    if quarantined_cands:
        errors_found = True
        lines.extend([
            "### Generation & Validation Quarantine Details",
            "",
            "| Candidate ID | Target Symbol | Validation Status | Quarantine / Failure Reason | Quarantined Artifact |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ])
        for c in quarantined_cands:
            link_str = (
                f"[`{file_link_by_cand[c.candidate_id]}`](./{file_link_by_cand[c.candidate_id]})"
                if c.candidate_id in file_link_by_cand
                else "-"
            )
            q_reason = _escape_md_cell(c.quarantine_reason)
            lines.append(
                f"| `{c.candidate_id}` | `{c.target_symbol_name}` | `{c.validation_status.value}` | {q_reason} | {link_str} |"
            )
        lines.append("")

    # E. Execution Failures (including Baseline Regression Suite and Candidate Tests)
    failed_baseline = (
        state.baseline_evidence
        if state.baseline_evidence is not None and (state.baseline_evidence.exit_code != 0 or _is_timed_out(state.baseline_evidence))
        else None
    )
    failed_candidates = [ev for ev in state.evidences if ev.exit_code != 0 or _is_timed_out(ev)]

    if failed_baseline is not None or failed_candidates:
        errors_found = True
        lines.extend([
            "### Execution Failures & Traceback Snippets",
            "",
        ])
        if failed_baseline is not None:
            lines.extend(_format_evidence_snippet("Baseline Regression Tests (Existing Tests)", failed_baseline))
        for ev in failed_candidates:
            cand_id = ev.candidate_id or "unknown"
            lines.extend(_format_evidence_snippet(f"Candidate `{cand_id}`", ev))

    if not errors_found:
        lines.extend([
            "> [!NOTE]",
            "> No process errors, validation rejections, or execution failures were encountered during this run.",
            "",
        ])

    # 4. Test Candidates Table (with clickable file links and Timed Out column)
    lines.extend([
        "---",
        "",
        "## 4. Test Candidates & Validation Status",
        "",
        "| Candidate ID | Target Symbol | Validation Status | Details / Reason | Exit Code | Timed Out? | Duration | File Link |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
    ])

    for c in state.candidates:
        ev = ev_map.get(c.candidate_id)
        exit_code_str = str(ev.exit_code) if ev is not None else "-"
        timed_out_str = "**YES**" if (ev is not None and _is_timed_out(ev)) else ("No" if ev is not None else "-")
        dur_str = f"{ev.duration_sec:.2f}s" if ev is not None else "-"
        if c.candidate_id in file_link_by_cand:
            rel_link = file_link_by_cand[c.candidate_id]
            fn_str = f"[`{rel_link}`](./{rel_link})"
        else:
            fn_str = "-"
        reason_str = _escape_md_cell(c.quarantine_reason)

        lines.append(
            f"| `{c.candidate_id}` | `{c.target_symbol_name}` | `{c.validation_status.value}` | {reason_str} | {exit_code_str} | {timed_out_str} | {dur_str} | {fn_str} |"
        )
    lines.append("")

    # 5. Coverage Telemetry & Deltas (including Baseline Regression)
    has_baseline_cov = state.baseline_evidence is not None and (
        state.baseline_evidence.line_coverage is not None or state.baseline_evidence.branch_coverage is not None
    )
    cov_evidences = [ev for ev in state.evidences if ev.line_coverage is not None or ev.line_coverage_delta is not None]

    if has_baseline_cov or cov_evidences:
        lines.extend([
            "---",
            "",
            "## 5. Coverage Telemetry & Deltas",
            "",
            "| Target / Candidate | Line Cov | Line Delta | Branch Cov | Branch Delta | Exit Code | Duration |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])

        # Add Baseline row first if present
        if has_baseline_cov and state.baseline_evidence is not None:
            base = state.baseline_evidence
            b_line = f"{base.line_coverage:.1f}%" if base.line_coverage is not None else "-"
            b_branch = f"{base.branch_coverage:.1f}%" if base.branch_coverage is not None else "-"
            lines.append(
                f"| **Baseline** (Existing Tests) | {b_line} | - | {b_branch} | - | `{base.exit_code}` | {base.duration_sec:.2f}s |"
            )

        # Add Candidates coverage rows
        for ev in cov_evidences:
            line_str = f"{ev.line_coverage:.1f}%" if ev.line_coverage is not None else "-"
            l_delta = f"{ev.line_coverage_delta:+.1f}%" if ev.line_coverage_delta is not None else "-"
            branch_str = f"{ev.branch_coverage:.1f}%" if ev.branch_coverage is not None else "-"
            b_delta = f"{ev.branch_coverage_delta:+.1f}%" if ev.branch_coverage_delta is not None else "-"
            exit_str = f"`{ev.exit_code}`"
            dur_str = f"{ev.duration_sec:.2f}s"
            lines.append(f"| `{ev.candidate_id or 'unknown'}` | {line_str} | {l_delta} | {branch_str} | {b_delta} | {exit_str} | {dur_str} |")
        lines.append("")

    # 6. Failure Diagnoses Table (with Category & Confidence highlighted clearly)
    if state.diagnoses:
        lines.extend([
            "---",
            "",
            "## 6. Failure Diagnoses & Triage Details",
            "",
            "| Diagnosis ID | Evidence ID | Category | Confidence | Engine | Is App Bug? | Explanation |",
            "| :--- | :--- | :--- | :---: | :--- | :---: | :--- |",
        ])
        for d in state.diagnoses:
            bug_flag = "**YES**" if d.is_application_bug else "No"
            conf_str = f"`{d.confidence:.2f}` ({int(d.confidence * 100)}%)"
            lines.append(
                f"| `{d.diagnosis_id}` | `{d.evidence_id}` | `{d.canonical_category.value}` | {conf_str} | `{d.triage_engine.value}` | {bug_flag} | {_escape_md_cell(d.explanation)} |"
            )
        lines.append("")

    return "\n".join(lines)
