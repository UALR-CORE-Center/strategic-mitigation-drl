#!/usr/bin/env python3
"""
generate_repo_manifest.py

Generate a repository manifest that gives an LLM a useful view of a repo:
- full folder tree
- important file candidates
- optional previews of key text files
- dependency file detection
- script / entrypoint hints

Usage:
    python generate_repo_manifest.py /path/to/repo
    python generate_repo_manifest.py . --output repo_manifest.md
    python generate_repo_manifest.py . --max-preview-lines 60 --max-file-size-kb 256

Notes:
- Skips common large / irrelevant folders by default.
- Avoids reading binary files.
- Truncates previews to keep the manifest compact.
- Intended for prompt/context generation, not archival fidelity.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
from pathlib import Path
from typing import Iterable, List, Sequence


DEFAULT_EXCLUDE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".vscode",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "dist",
    "build",
    "target",
    "coverage",
    ".next",
    ".nuxt",
    ".terraform",
    ".serverless",
    ".cache",
    "tmp",
    "temp",
}

DEFAULT_EXCLUDE_FILE_GLOBS = {
    "*.pyc",
    "*.pyo",
    "*.pyd",
    "*.so",
    "*.dll",
    "*.dylib",
    "*.class",
    "*.jar",
    "*.war",
    "*.zip",
    "*.tar",
    "*.gz",
    "*.7z",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.bmp",
    "*.webp",
    "*.ico",
    "*.pdf",
    "*.mp4",
    "*.mov",
    "*.avi",
    "*.mp3",
    "*.wav",
    "*.bin",
    "*.lock",
    "*.min.js",
    "*.min.css",
}

DEPENDENCY_FILES = [
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "Pipfile",
    "Pipfile.lock",
    "poetry.lock",
    "setup.py",
    "setup.cfg",
    "environment.yml",
    "package.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "bun.lockb",
    "Cargo.toml",
    "Cargo.lock",
    "go.mod",
    "go.sum",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle",
    "Gemfile",
    "Gemfile.lock",
    "composer.json",
    "composer.lock",
    "Makefile",
    "docker-compose.yml",
    "docker-compose.yaml",
    "Dockerfile",
]

HIGH_VALUE_FILES = [
    "README.md",
    "README.rst",
    "README.txt",
    "CONTRIBUTING.md",
    "ARCHITECTURE.md",
    "docs/index.md",
    ".github/workflows",
]


def parse_args() -> argparse.Namespace:
    root_directory = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description="Generate a repo manifest for LLM context.")
    parser.add_argument(
        "repo",
        nargs="?",
        default=root_directory,
    )
    parser.add_argument(
        "--output",
        default=root_directory / "repo_manifest.md",
        help="Output markdown file path (default: <root>/repo_manifest.md).",
    )
    parser.add_argument(
        "--max-preview-lines",
        type=int,
        default=40,
        help="Maximum number of preview lines per file (default: 40).",
    )
    parser.add_argument(
        "--max-file-size-kb",
        type=int,
        default=200,
        help="Maximum file size in KB to preview (default: 200).",
    )
    parser.add_argument(
        "--max-preview-files",
        type=int,
        default=20,
        help="Maximum number of file previews to include (default: 20).",
    )
    parser.add_argument(
        "--max-tree-entries",
        type=int,
        default=5000,
        help="Maximum number of entries to include in the folder tree (default: 5000).",
    )
    parser.add_argument(
        "--include-hidden",
        action="store_true",
        help="Include hidden files/directories except excluded ones.",
    )
    parser.add_argument(
        "--extra-exclude-dir",
        action="append",
        default=[],
        help="Additional directory name to exclude. Can be repeated.",
    )
    parser.add_argument(
        "--extra-exclude-glob",
        action="append",
        default=[],
        help="Additional file glob to exclude. Can be repeated.",
    )
    return parser.parse_args()


def is_hidden(path: Path) -> bool:
    return any(part.startswith(".") for part in path.parts if part not in {".", ".."})


def is_binary_file(path: Path, sniff_bytes: int = 4096) -> bool:
    try:
        with path.open("rb") as f:
            chunk = f.read(sniff_bytes)
        if b"\x00" in chunk:
            return True
        if not chunk:
            return False
        # Heuristic: many non-text bytes suggests binary.
        textish = sum(
            byte in b"\t\n\r\f\b" or 32 <= byte <= 126
            for byte in chunk
        )
        return (textish / len(chunk)) < 0.85
    except OSError:
        return True


def sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:12]


def should_exclude_file(path: Path, exclude_globs: Sequence[str]) -> bool:
    name = path.name
    return any(fnmatch.fnmatch(name, pattern) for pattern in exclude_globs)


def should_skip_path(
    path: Path,
    root: Path,
    exclude_dirs: set[str],
    exclude_globs: Sequence[str],
    include_hidden: bool,
) -> bool:
    rel = path.relative_to(root)

    if not include_hidden and is_hidden(rel):
        # Still allow common top-level config files if explicitly useful
        if rel.name not in {".gitignore", ".env.example"}:
            return True

    if path.is_dir() and path.name in exclude_dirs:
        return True

    if path.is_file() and should_exclude_file(path, exclude_globs):
        return True

    return False


def build_tree_lines(
    root: Path,
    exclude_dirs: set[str],
    exclude_globs: Sequence[str],
    include_hidden: bool,
    max_entries: int,
) -> List[str]:
    lines: List[str] = [f"{root.name}/"]
    count = 0

    def walk(directory: Path, prefix: str = "") -> None:
        nonlocal count
        if count >= max_entries:
            return

        try:
            entries = sorted(
                directory.iterdir(),
                key=lambda p: (p.is_file(), p.name.lower()),
            )
        except OSError:
            return

        filtered = [
            p for p in entries
            if not should_skip_path(p, root, exclude_dirs, exclude_globs, include_hidden)
        ]

        for idx, entry in enumerate(filtered):
            if count >= max_entries:
                return

            connector = "└── " if idx == len(filtered) - 1 else "├── "
            rel_name = entry.name + ("/" if entry.is_dir() else "")
            lines.append(f"{prefix}{connector}{rel_name}")
            count += 1

            if entry.is_dir():
                extension = "    " if idx == len(filtered) - 1 else "│   "
                walk(entry, prefix + extension)

    walk(root)
    if count >= max_entries:
        lines.append("... (tree truncated)")
    return lines


def collect_files(
    root: Path,
    exclude_dirs: set[str],
    exclude_globs: Sequence[str],
    include_hidden: bool,
) -> List[Path]:
    files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        current_dir = Path(dirpath)

        # Prune excluded dirs in-place for os.walk efficiency
        kept_dirs = []
        for d in dirnames:
            p = current_dir / d
            if not should_skip_path(p, root, exclude_dirs, exclude_globs, include_hidden):
                kept_dirs.append(d)
        dirnames[:] = sorted(kept_dirs)

        for filename in sorted(filenames):
            p = current_dir / filename
            if should_skip_path(p, root, exclude_dirs, exclude_globs, include_hidden):
                continue
            files.append(p)

    return files


def classify_file(path: Path, root: Path) -> str:
    rel = path.relative_to(root).as_posix().lower()
    name = path.name.lower()

    if name in {f.lower() for f in DEPENDENCY_FILES}:
        return "dependency"

    if name.startswith("readme") or name in {
        "contributing.md",
        "architecture.md",
        "makefile",
        "dockerfile",
    }:
        return "high-value"

    if "/test" in rel or rel.startswith("tests/") or name.startswith("test_"):
        return "test"

    if name in {"main.py", "app.py", "manage.py", "cli.py", "__main__.py", "index.js", "server.js"}:
        return "entrypoint"

    if "/scripts/" in rel or rel.startswith("scripts/") or rel.startswith("bin/"):
        return "script"

    return "general"


def rank_preview_candidates(files: Iterable[Path], root: Path) -> List[Path]:
    def score(path: Path) -> tuple[int, str]:
        rel = path.relative_to(root).as_posix()
        name = path.name.lower()

        points = 0
        if name in {f.lower() for f in DEPENDENCY_FILES}:
            points += 100
        if name.startswith("readme"):
            points += 95
        if name in {"main.py", "app.py", "manage.py", "cli.py", "__main__.py", "index.js", "server.js"}:
            points += 85
        if "script" in rel or rel.startswith("bin/"):
            points += 70
        if "test" in rel:
            points += 30
        if path.suffix.lower() in {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".sh", ".md", ".toml", ".yml", ".yaml", ".json"}:
            points += 20
        points -= len(rel) // 20
        return (-points, rel.lower())

    return sorted(files, key=score)


def file_size_kb(path: Path) -> float:
    try:
        return path.stat().st_size / 1024
    except OSError:
        return float("inf")


def read_text_preview(path: Path, max_lines: int) -> str | None:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return None

    preview = "".join(lines[:max_lines]).rstrip()
    if len(lines) > max_lines:
        preview += "\n... (truncated)"
    return preview


def guess_purpose(path: Path, root: Path) -> str:
    name = path.name.lower()
    rel = path.relative_to(root).as_posix()

    if name.startswith("readme"):
        return "Project overview and setup instructions."
    if name == "pyproject.toml":
        return "Python packaging, build system, tooling, and dependencies."
    if name == "package.json":
        return "JavaScript/Node package metadata, scripts, and dependencies."
    if name in {"requirements.txt", "requirements-dev.txt"}:
        return "Python dependency list."
    if name in {"dockerfile", "docker-compose.yml", "docker-compose.yaml"}:
        return "Containerization and local environment setup."
    if name in {"main.py", "app.py", "manage.py", "cli.py", "__main__.py"}:
        return "Likely Python entrypoint or command interface."
    if name in {"index.js", "server.js"}:
        return "Likely JavaScript application entrypoint."
    if rel.startswith("scripts/") or rel.startswith("bin/"):
        return "Utility or automation script."
    if "test" in rel.lower():
        return "Automated tests."
    if rel.startswith("docs/"):
        return "Project documentation."
    return "Potentially relevant source or configuration file."


def make_manifest(
    root: Path,
    all_files: List[Path],
    tree_lines: List[str],
    max_preview_lines: int,
    max_file_size_kb: int,
    max_preview_files: int,
) -> str:
    rel_files = [p.relative_to(root).as_posix() for p in all_files]

    dependency_hits = [p for p in all_files if p.name in DEPENDENCY_FILES]
    classified = {
        "entrypoints": [],
        "scripts": [],
        "tests": [],
        "high_value": [],
    }

    for path in all_files:
        kind = classify_file(path, root)
        rel = path.relative_to(root).as_posix()
        if kind == "entrypoint":
            classified["entrypoints"].append(rel)
        elif kind == "script":
            classified["scripts"].append(rel)
        elif kind == "test":
            classified["tests"].append(rel)
        elif kind in {"high-value", "dependency"}:
            classified["high_value"].append(rel)

    preview_candidates = rank_preview_candidates(all_files, root)
    preview_files: List[Path] = []
    for path in preview_candidates:
        if len(preview_files) >= max_preview_files:
            break
        if is_binary_file(path):
            continue
        if file_size_kb(path) > max_file_size_kb:
            continue
        preview_files.append(path)

    lines: List[str] = []
    lines.append(f"# Repository Manifest: {root.name}")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- Repo root: `{root.resolve()}`")
    lines.append(f"- Total files included: {len(all_files)}")
    lines.append(f"- Dependency/config files found: {len(dependency_hits)}")
    lines.append(f"- Candidate entrypoints: {len(classified['entrypoints'])}")
    lines.append(f"- Candidate scripts: {len(classified['scripts'])}")
    lines.append(f"- Candidate tests: {len(classified['tests'])}")
    lines.append("")

    lines.append("## Folder Tree")
    lines.append("```text")
    lines.extend(tree_lines)
    lines.append("```")
    lines.append("")

    lines.append("## Dependency and Build Files")
    if dependency_hits:
        for path in dependency_hits:
            rel = path.relative_to(root).as_posix()
            lines.append(f"- `{rel}` — {guess_purpose(path, root)}")
    else:
        lines.append("- None detected from the built-in dependency file list.")
    lines.append("")

    lines.append("## Candidate Entrypoints")
    if classified["entrypoints"]:
        for rel in classified["entrypoints"]:
            lines.append(f"- `{rel}`")
    else:
        lines.append("- None detected.")
    lines.append("")

    lines.append("## Candidate Scripts")
    if classified["scripts"]:
        for rel in classified["scripts"][:100]:
            lines.append(f"- `{rel}`")
        if len(classified["scripts"]) > 100:
            lines.append(f"- ... and {len(classified['scripts']) - 100} more")
    else:
        lines.append("- None detected.")
    lines.append("")

    lines.append("## Candidate High-Value Files")
    shown_high_value = set(classified["high_value"])
    for rel in sorted(shown_high_value)[:100]:
        lines.append(f"- `{rel}`")
    if not shown_high_value:
        lines.append("- None detected.")
    lines.append("")

    lines.append("## Candidate Test Files")
    if classified["tests"]:
        for rel in classified["tests"][:100]:
            lines.append(f"- `{rel}`")
        if len(classified["tests"]) > 100:
            lines.append(f"- ... and {len(classified['tests']) - 100} more")
    else:
        lines.append("- None detected.")
    lines.append("")

    lines.append("## File Inventory")
    lines.append("```text")
    for rel in rel_files[:5000]:
        lines.append(rel)
    if len(rel_files) > 5000:
        lines.append(f"... ({len(rel_files) - 5000} more files omitted)")
    lines.append("```")
    lines.append("")

    lines.append("## Selected File Previews")
    if not preview_files:
        lines.append("No text previews included.")
    else:
        for path in preview_files:
            rel = path.relative_to(root).as_posix()
            preview = read_text_preview(path, max_preview_lines)
            if preview is None:
                continue
            lines.append(f"### `{rel}`")
            lines.append(f"- Purpose: {guess_purpose(path, root)}")
            lines.append(f"- Size: {file_size_kb(path):.1f} KB")
            lines.append(f"- Preview hash: `{sha256_short(preview)}`")
            lines.append("")
            lines.append("```text")
            lines.append(preview)
            lines.append("```")
            lines.append("")

    lines.append("## Suggested Prompt Use")
    lines.append(
        "Use this manifest alongside your prompt. Ask the model to preserve project conventions, "
        "import paths, dependency style, and script location patterns shown above."
    )
    lines.append("")

    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    root = Path(args.repo).resolve()

    if not root.exists():
        raise SystemExit(f"Repository path does not exist: {root}")
    if not root.is_dir():
        raise SystemExit(f"Repository path is not a directory: {root}")

    exclude_dirs = set(DEFAULT_EXCLUDE_DIRS) | set(args.extra_exclude_dir)
    exclude_globs = list(DEFAULT_EXCLUDE_FILE_GLOBS) + list(args.extra_exclude_glob)

    tree_lines = build_tree_lines(
        root=root,
        exclude_dirs=exclude_dirs,
        exclude_globs=exclude_globs,
        include_hidden=args.include_hidden,
        max_entries=args.max_tree_entries,
    )

    all_files = collect_files(
        root=root,
        exclude_dirs=exclude_dirs,
        exclude_globs=exclude_globs,
        include_hidden=args.include_hidden,
    )

    manifest = make_manifest(
        root=root,
        all_files=all_files,
        tree_lines=tree_lines,
        max_preview_lines=args.max_preview_lines,
        max_file_size_kb=args.max_file_size_kb,
        max_preview_files=args.max_preview_files,
    )

    output_path = Path(args.output).resolve()
    output_path.write_text(manifest, encoding="utf-8")
    print(f"Wrote manifest to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())