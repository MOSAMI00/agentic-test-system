"""
Static repository layout discovery and container path projection utilities (A-15a, Option T1).

Layer-2 core module: zero dependency on GitPython or any Layer-3 package
(analysis, validation, execution). Never imports or executes target code (INV-01 / NFR-01).
All configuration file reads are confined by ``is_safe_repo_file`` (A-19a Option A).
"""

import configparser
from pathlib import Path
import tomllib
from typing import Iterable, List, Literal, Optional, Tuple

from agentic_test.core.models import ProjectLayout
from agentic_test.core.paths import is_safe_repo_file


def _normalize_rel_entry(raw: str) -> Optional[Path]:
    """
    Normalizes a configuration path entry to a clean repository-relative Path.
    Rejects empty strings, absolute paths, and parent traversals ('..').
    """
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned == ".":
        return Path(".")
    # Strip trailing slashes without losing internal path separators
    stripped = cleaned.replace("\\", "/").strip("/")
    if not stripped or stripped == ".":
        return Path(".")
    p = Path(stripped)
    if p.is_absolute() or ".." in p.parts:
        return None
    return p


def _split_ini_or_toml_paths(value: object) -> List[Path]:
    """Extracts normalized relative paths from a TOML/INI string or list value."""
    entries: List[str] = []
    if isinstance(value, str):
        entries = value.split()
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                entries.append(item)
    result: List[Path] = []
    for entry in entries:
        norm = _normalize_rel_entry(entry)
        if norm is not None:
            result.append(norm)
    return result


def _dedupe_paths(paths: Iterable[Path]) -> Tuple[Path, ...]:
    seen: set[str] = set()
    out: List[Path] = []
    for p in paths:
        key = p.as_posix()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return tuple(out)


def _read_toml_safe(repo_root: Path, rel_name: str) -> dict[str, object]:
    if not is_safe_repo_file(repo_root, Path(rel_name)):
        return {}
    full_path = repo_root / rel_name
    try:
        data = tomllib.loads(full_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}


def _read_ini_safe(repo_root: Path, rel_name: str) -> configparser.ConfigParser:
    parser = configparser.ConfigParser()
    if not is_safe_repo_file(repo_root, Path(rel_name)):
        return parser
    full_path = repo_root / rel_name
    try:
        parser.read_string(full_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, configparser.Error):
        return configparser.ConfigParser()
    return parser


def _has_src_package(repo_root: Path) -> bool:
    """Returns True when ``src/__init__.py`` exists (making ``src`` a Python package)."""
    return (repo_root / "src" / "__init__.py").is_file()


def _source_root_from_package_dir_entry(pkg_key: str, raw_dir: str) -> Optional[Path]:
    """
    Derives the enclosing import source root from a setuptools ``package-dir`` entry (WP-11.4).

    - Empty key (``""``): returns the normalized directory directly.
    - Named package or dotted subpackage (``"my_pkg"`` or ``"a.b"``): ascends ``depth``
      parent levels to yield the enclosing import root.
    """
    norm = _normalize_rel_entry(raw_dir)
    if norm is None:
        return None
    cleaned_key = pkg_key.strip()
    if not cleaned_key:
        return norm
    segments = [seg for seg in cleaned_key.split(".") if seg]
    if not segments:
        return norm
    depth = len(segments)
    norm_parts = () if norm == Path(".") else norm.parts
    if depth > len(norm_parts):
        return None
    if depth == len(norm_parts):
        return Path(".")
    return Path(*norm_parts[:-depth])


def discover_project_layout(repo_path: Path) -> ProjectLayout:
    """
    Statically inspects ``pyproject.toml``, ``pytest.ini``, and ``setup.cfg`` under
    ``repo_path`` to produce an immutable ``ProjectLayout`` value object.

    Never executes ``setup.py``, never imports target code, and guards every config
    read with ``is_safe_repo_file`` (A-19a Option A).
    """
    if not repo_path.exists() or not repo_path.is_dir():
        return ProjectLayout()

    source_root_candidates: List[Path] = []
    pythonpath_candidates: List[Path] = []
    test_path_candidates: List[Path] = []

    # 1. pyproject.toml (PEP 621 / pytest / setuptools / Poetry / Hatch)
    toml_data = _read_toml_safe(repo_path, "pyproject.toml")
    tool = toml_data.get("tool")
    if isinstance(tool, dict):
        # [tool.pytest.ini_options]
        pytest_cfg = tool.get("pytest")
        if isinstance(pytest_cfg, dict):
            ini_opts = pytest_cfg.get("ini_options")
            if isinstance(ini_opts, dict):
                pythonpath_candidates.extend(_split_ini_or_toml_paths(ini_opts.get("pythonpath")))
                test_path_candidates.extend(_split_ini_or_toml_paths(ini_opts.get("testpaths")))

        # [tool.setuptools] and [tool.setuptools.packages.find]
        setuptools_cfg = tool.get("setuptools")
        if isinstance(setuptools_cfg, dict):
            pkg_dir = setuptools_cfg.get("package-dir")
            if isinstance(pkg_dir, dict):
                root_dir_val = pkg_dir.get("")
                if isinstance(root_dir_val, str):
                    norm = _source_root_from_package_dir_entry("", root_dir_val)
                    if norm is not None:
                        source_root_candidates.append(norm)
                else:
                    for key, val in pkg_dir.items():
                        if isinstance(key, str) and isinstance(val, str):
                            norm = _source_root_from_package_dir_entry(key, val)
                            if norm is not None:
                                source_root_candidates.append(norm)
            packages_cfg = setuptools_cfg.get("packages")
            if isinstance(packages_cfg, dict):
                find_cfg = packages_cfg.get("find")
                if isinstance(find_cfg, dict):
                    source_root_candidates.extend(_split_ini_or_toml_paths(find_cfg.get("where")))

        # [tool.poetry].packages
        poetry_cfg = tool.get("poetry")
        if isinstance(poetry_cfg, dict):
            poetry_pkgs = poetry_cfg.get("packages")
            if isinstance(poetry_pkgs, list):
                for entry in poetry_pkgs:
                    if isinstance(entry, dict) and isinstance(entry.get("from"), str):
                        norm = _normalize_rel_entry(entry["from"])
                        if norm is not None:
                            source_root_candidates.append(norm)

        # [tool.hatch.build.targets.wheel].packages
        hatch_cfg = tool.get("hatch")
        if isinstance(hatch_cfg, dict):
            build_cfg = hatch_cfg.get("build")
            if isinstance(build_cfg, dict):
                targets_cfg = build_cfg.get("targets")
                if isinstance(targets_cfg, dict):
                    wheel_cfg = targets_cfg.get("wheel")
                    if isinstance(wheel_cfg, dict):
                        wheel_pkgs = wheel_cfg.get("packages")
                        if isinstance(wheel_pkgs, list):
                            for item in wheel_pkgs:
                                if isinstance(item, str):
                                    norm = _normalize_rel_entry(item)
                                    if norm is not None and norm.parent != Path("."):
                                        source_root_candidates.append(norm.parent)

    # 2. pytest.ini
    pytest_ini = _read_ini_safe(repo_path, "pytest.ini")
    if pytest_ini.has_section("pytest"):
        if pytest_ini.has_option("pytest", "pythonpath"):
            pythonpath_candidates.extend(
                _split_ini_or_toml_paths(pytest_ini.get("pytest", "pythonpath"))
            )
        if pytest_ini.has_option("pytest", "testpaths"):
            test_path_candidates.extend(
                _split_ini_or_toml_paths(pytest_ini.get("pytest", "testpaths"))
            )

    # 3. setup.cfg
    setup_cfg = _read_ini_safe(repo_path, "setup.cfg")
    if setup_cfg.has_section("tool:pytest"):
        if setup_cfg.has_option("tool:pytest", "pythonpath"):
            pythonpath_candidates.extend(
                _split_ini_or_toml_paths(setup_cfg.get("tool:pytest", "pythonpath"))
            )
        if setup_cfg.has_option("tool:pytest", "testpaths"):
            test_path_candidates.extend(
                _split_ini_or_toml_paths(setup_cfg.get("tool:pytest", "testpaths"))
            )
    if setup_cfg.has_section("options") and setup_cfg.has_option("options", "package_dir"):
        raw_pkg_dir = setup_cfg.get("options", "package_dir")
        for line in raw_pkg_dir.splitlines():
            if "=" in line:
                key, val = line.split("=", 1)
                norm = _source_root_from_package_dir_entry(key, val)
                if norm is not None:
                    source_root_candidates.append(norm)
    if setup_cfg.has_section("options.packages.find") and setup_cfg.has_option(
        "options.packages.find", "where"
    ):
        source_root_candidates.extend(
            _split_ini_or_toml_paths(setup_cfg.get("options.packages.find", "where"))
        )

    pythonpaths = _dedupe_paths(pythonpath_candidates)
    test_paths = _dedupe_paths(test_path_candidates)

    # Combine explicit source roots with configured pythonpaths (when no explicit packaging root)
    combined_roots = list(source_root_candidates)
    if not combined_roots and pythonpaths:
        combined_roots.extend(pythonpaths)

    src_is_non_pkg_dir = (repo_path / "src").is_dir() and not _has_src_package(repo_path)

    layout_kind: Literal["src", "flat", "custom"]
    if combined_roots:
        deduped_roots = _dedupe_paths(combined_roots)
        if deduped_roots == (Path("src"),) and not _has_src_package(repo_path):
            layout_kind = "src"
        elif any(r != Path(".") for r in deduped_roots):
            layout_kind = "custom"
        else:
            layout_kind = "flat"
        source_roots = deduped_roots
    elif src_is_non_pkg_dir:
        layout_kind = "src"
        source_roots = (Path("src"),)
    else:
        layout_kind = "flat"
        source_roots = (Path("."),)

    return ProjectLayout(
        layout_kind=layout_kind,
        source_roots=source_roots,
        pythonpaths=pythonpaths,
        test_paths=test_paths,
    )


def build_container_pythonpath(
    layout: ProjectLayout,
    existing_pythonpath: Optional[str] = None,
) -> str:
    """
    Projects repository-relative ``ProjectLayout`` paths into container mount paths
    under ``/workspace/src`` without leaking host filesystem paths.
    """
    python_paths: List[str] = ["/workspace/src", "/workspace"]
    for rel in (*layout.source_roots, *layout.pythonpaths):
        if rel == Path("."):
            continue
        container_p = f"/workspace/src/{rel.as_posix().strip('/')}"
        if container_p not in python_paths:
            python_paths.insert(0, container_p)

    base = ":".join(python_paths)
    if existing_pythonpath:
        return f"{base}:{existing_pythonpath}"
    return base


def default_container_cov_source(
    layout: ProjectLayout,
    fallback: str = "/workspace/src",
) -> str:
    """
    Returns the default container ``--cov`` target path for a ``ProjectLayout``.
    Uses ``/workspace/src/<root>`` for custom layouts with a non-dot source root;
    preserves ``fallback`` for standard/flat layouts.
    """
    if layout.layout_kind == "custom":
        for root in layout.source_roots:
            if root != Path("."):
                return f"/workspace/src/{root.as_posix().strip('/')}"
    return fallback
