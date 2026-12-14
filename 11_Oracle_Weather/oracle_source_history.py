"""Verify relocated oracle files without rewriting historical run records.

Data and fitted artifacts still require exact byte hashes. Only explicitly
recorded source revisions are compatible with old fits. Legacy AST hashes are
matched to archived bytes, never recomputed using a different Python AST schema.
"""

import ast
import hashlib
import json
from pathlib import Path, PureWindowsPath
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]


def history_record():
    return json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))


def moved_path(relative, reverse=False):
    """Translate recorded directory names, keeping historical records intact."""
    relative = PureWindowsPath(relative).as_posix()
    for old, new in history_record().get("directory_moves", {}).items():
        source, target = (new, old) if reverse else (old, new)
        if relative == source or relative.startswith(source + "/"):
            return target + relative[len(source):]
    return relative


def resolve_path(filename, root=None):
    """Resolve a relative/current path or a recorded legacy root into this copy.

    Legacy Windows paths are parsed even on Linux. Never fall back to the old
    installation, and reject traversal outside the relocated project.
    """
    root = Path(root or ROOT).resolve()
    text = str(filename)
    windows = PureWindowsPath(text)
    if ".." in windows.parts:
        raise ValueError(f"Parent traversal in recorded path: {filename}")
    local = Path(text)
    if local.is_absolute() and local.resolve().is_relative_to(root):
        relative = local.resolve().relative_to(root).as_posix()
    elif windows.is_absolute():
        for old_root in history_record().get("legacy_roots", []):
            try:
                relative = windows.relative_to(PureWindowsPath(old_root)).as_posix()
            except ValueError:
                continue
            break
        else:
            raise ValueError(f"Unrecognized absolute project path: {filename}")
    elif local.is_absolute() or windows.drive or windows.root:
        raise ValueError(f"Path outside the project: {filename}")
    else:
        relative = windows.as_posix()
    result = (root / moved_path(relative)).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Recorded path escapes the project: {filename}")
    return result


def relative_path(filename, root=None):
    root = Path(root or ROOT).resolve()
    return resolve_path(filename, root).relative_to(root).as_posix()


def portable_paths(value, root=None):
    """Normalize path fields/keys, keeping all settings and hash values intact."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            key, item = portable_paths(key, root), portable_paths(item, root)
            if key in result and result[key] != item:
                raise ValueError(f"Conflicting relocated records for {key}")
            result[key] = item
        return result
    if isinstance(value, list):
        return [portable_paths(item, root) for item in value]
    if isinstance(value, str) and (Path(value).is_absolute() or PureWindowsPath(value).is_absolute()):
        return relative_path(value, root)
    if isinstance(value, str):
        normalized = moved_path(value)
        if normalized != PureWindowsPath(value).as_posix():
            return normalized
    return value


def source_digest(content, runner_ast=False):
    """Hash bytes, or normalized runner source excluding four run controls.

    ``runner_ast`` retains the old API name. AST is used only to locate complete
    assignment lines; its version-dependent representation is never hashed.
    """
    if runner_ast:
        source = content.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        lines = source.splitlines(keepends=True)
        controls = {"WINDOW_SELECTION", "MODEL_SELECTION", "SEED_SELECTION", "DEVICE"}
        for node in ast.parse(source).body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name) and node.targets[0].id in controls):
                # Only omit a literal setting occupying its own complete line(s).
                ast.literal_eval(node.value)
                segment = "".join(lines[node.lineno - 1:node.end_lineno])
                if segment.strip() == ast.get_source_segment(source, node).strip():
                    lines[node.lineno - 1:node.end_lineno] = [""] * (node.end_lineno - node.lineno + 1)
        content = ("oracle-runner-source-v1\n" + "".join(lines)).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def _known_readability_version(path, content, expected, runner_ast, root=None):
    """Accept listed source revisions, backed by the unchanged original ZIP."""
    path = Path(path).resolve()
    root = Path(root or ROOT).resolve()
    if not path.is_relative_to(root):
        return False
    history = history_record()
    relative = moved_path(path.relative_to(root).as_posix(), reverse=True)
    record = history["files"].get(relative)
    if record is None:
        return False
    raw_versions = {
        record[k]
        for k in (
            "original_sha256", "readable_sha256", "portable_sha256",
            "sectioned_sha256", "cleanup_sha256", "reorganized_sha256",
            "results_relocation_sha256", "folder_order_sha256", "simplified_sha256",
            "merged_sha256", "folder_rename_20261211_sha256",
        )
        if k in record
    }
    if runner_ast:
        current_known = source_digest(content, True) in record.get("portable_runner_hashes", [])
        expected_known = expected in (
            record.get("legacy_runner_ast_hashes", []) + record.get("portable_runner_hashes", [])
        )
    else:
        current_known = source_digest(content) in raw_versions
        expected_known = expected in raw_versions
    if not current_known or not expected_known:
        return False
    if source_digest(Path(__file__).read_bytes()) != history["verifier_sha256"]:
        raise ValueError("Source-history verifier has changed")
    archive = resolve_path(history["archive"], root)
    if source_digest(archive.read_bytes()) != history["archive_sha256"]:
        raise ValueError("Original oracle source archive has changed")
    with ZipFile(archive) as saved:
        original = saved.read(relative)
    if source_digest(original) != record["original_sha256"]:
        raise ValueError(f"Archived oracle source has changed: {relative}")
    return True


def verify_code(entries, runner_path=None, root=None):
    """Verify exact hashes or documented revisions; never relax data checks."""
    runner_path = Path(runner_path).resolve() if runner_path is not None else None
    for filename, expected in entries.items():
        path = resolve_path(filename, root)
        relative = relative_path(path, root)
        retired = history_record().get("retired_sources", {}).get(relative)
        if not path.exists() and retired is not None:
            # Old run records remain unchanged. Check the archived source AND
            # its explicitly verified replacement, without executing old code.
            replacement = resolve_path(retired["replacement"], root)
            if source_digest(replacement.read_bytes()) != retired["replacement_sha256"]:
                raise ValueError(f"Retired source replacement changed: {replacement}")
            with ZipFile(resolve_path(history_record()["archive"], root)) as saved:
                original = saved.read(relative)
            if not _known_readability_version(path, original, expected, False, root):
                raise ValueError(f"Unknown retired source revision: {filename}")
            continue
        content = path.read_bytes()
        runner_ast = path == runner_path
        if source_digest(content, runner_ast) == expected:
            continue
        if not _known_readability_version(path, content, expected, runner_ast, root):
            raise ValueError(f"Changed oracle source, not a documented compatible revision: {path}")


def reuse_saved_contract(current, path, runner_path=None):
    """Preserve old signatures only for identical data, settings and known code.

    Paths are compared relative to this project. Legacy records did not store
    Python/hash-format metadata; do not invent those values for old estimates.
    Newly recorded Python versions must match when resuming new-format runs.
    """
    path = Path(path)
    if not path.exists():
        return current
    saved = json.loads(path.read_text(encoding="utf-8"))
    ignored = {"signature", "code_sha256"}
    ignored.update(key for key in ("python_version", "source_hash_format") if key not in saved)
    saved_settings = portable_paths({k: v for k, v in saved.items() if k not in ignored})
    current_settings = portable_paths({k: v for k, v in current.items() if k not in ignored})
    saved_code = portable_paths(saved["code_sha256"])
    current_code = portable_paths(current["code_sha256"])
    retired = history_record().get("retired_sources", {})
    saved_keys = {retired.get(key, {}).get("replacement", key) for key in saved_code}
    current_keys = {retired.get(key, {}).get("replacement", key) for key in current_code}
    if saved_settings != current_settings or saved_keys != current_keys:
        raise ValueError(f"Saved oracle settings or data changed: {path}; use a new output directory")
    verify_code(current["code_sha256"], runner_path)
    verify_code(saved["code_sha256"], runner_path)
    return saved
