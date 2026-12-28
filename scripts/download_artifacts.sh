
#!/usr/bin/env bash

set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

VERSION="v1.0.0"
ARCHIVE="corecapacity-runtime-${VERSION}.tar.gz"

BASE_URL="https://github.com/robanc/corecapacity-ai/releases/download/${VERSION}"

EXPECTED_SHA256="00fa2eec06a57ca7ebec3429463e389ef0dc9879ae62641d6f28aeae36fbe99b"

ARTIFACTS=(
    "models/tuned_best_model.joblib"
    "models/calibration.json"
    "data/processed/hourly_traffic.parquet"
)

echo "========================================"
echo "CoreCapacity AI Runtime Artifact Setup"
echo "Release: ${VERSION}"
echo "========================================"

# Validate required commands.
for cmd in curl sha256sum python3 mktemp; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "ERROR: Required command not found: $cmd" >&2
        exit 1
    fi
done

# Protect existing runtime artifacts.
for artifact in "${ARTIFACTS[@]}"; do
    if [[ -e "$ROOT/$artifact" || -L "$ROOT/$artifact" ]]; then
        echo "ERROR: Existing artifact detected:" >&2
        echo "  $ROOT/$artifact" >&2
        echo "Refusing to overwrite existing runtime files." >&2
        exit 1
    fi
done

# Temporary workspace is automatically removed.
WORK_DIR="$(mktemp -d)"
trap 'rm -rf -- "$WORK_DIR"' EXIT

ARCHIVE_PATH="$WORK_DIR/$ARCHIVE"
EXTRACT_DIR="$WORK_DIR/extracted"

mkdir -p "$EXTRACT_DIR"

# Optional local archive for offline validation.
if [[ $# -gt 1 ]]; then
    echo "Usage: $0 [local-runtime-archive]" >&2
    exit 1
fi

if [[ $# -eq 1 ]]; then
    echo "Using local archive: $1"
    cp -- "$1" "$ARCHIVE_PATH"
else
    echo "Downloading runtime release..."
    curl \
        --fail \
        --location \
        --retry 3 \
        --connect-timeout 15 \
        --max-time 300 \
        --proto '=https' \
        --proto-redir '=https' \
        --output "$ARCHIVE_PATH" \
        "$BASE_URL/$ARCHIVE"
fi

# Verify against the pinned archive checksum.
echo "Verifying archive SHA256..."

printf '%s  %s\n' \
    "$EXPECTED_SHA256" \
    "$ARCHIVE_PATH" | sha256sum -c -

# Validate archive members before extraction.
echo "Validating archive structure..."

python3 - "$ARCHIVE_PATH" "$EXTRACT_DIR" <<'PY'
import sys
import tarfile
from pathlib import Path, PurePosixPath

archive = Path(sys.argv[1])
destination = Path(sys.argv[2])

expected_files = {
    "models/tuned_best_model.joblib",
    "models/calibration.json",
    "data/processed/hourly_traffic.parquet",
    "LICENSE",
    "DATA_LICENSE.md",
    "ARTIFACTS.md",
    "SHA256SUMS.txt",
}

allowed_dirs = {
    ".",
    "models",
    "data",
    "data/processed",
}

seen = set()

with tarfile.open(archive, "r:gz") as tar:
    members = tar.getmembers()

    for member in members:
        path = PurePosixPath(member.name)
        name = path.as_posix()

        if path.is_absolute() or ".." in path.parts:
            raise SystemExit(
                f"ERROR: Unsafe archive path: {member.name}"
            )

        if member.isdir():
            if name not in allowed_dirs:
                raise SystemExit(
                    f"ERROR: Unexpected directory: {name}"
                )
            continue

        if not member.isfile():
            raise SystemExit(
                f"ERROR: Unsupported archive member: {name}"
            )

        if name not in expected_files:
            raise SystemExit(
                f"ERROR: Unexpected archive file: {name}"
            )

        if name in seen:
            raise SystemExit(
                f"ERROR: Duplicate archive file: {name}"
            )

        seen.add(name)

    if seen != expected_files:
        raise SystemExit(
            f"ERROR: Missing files: {expected_files - seen}"
        )

    for member in members:
        if not member.isfile():
            continue

        target = destination / PurePosixPath(member.name)
        target.parent.mkdir(parents=True, exist_ok=True)

        source = tar.extractfile(member)

        if source is None:
            raise SystemExit(
                f"ERROR: Cannot read {member.name}"
            )

        with source, target.open("xb") as output:
            import shutil
            shutil.copyfileobj(source, output)

print(f"PASS: Validated and extracted {len(seen)} files")
PY

# Verify all packaged files.
echo "Verifying internal file checksums..."

(
    cd "$EXTRACT_DIR"
    sha256sum --strict -c SHA256SUMS.txt
)

# Install runtime files without replacing existing files.
echo "Installing runtime artifacts..."

python3 - "$ROOT" "$EXTRACT_DIR" <<'PY'
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
source = Path(sys.argv[2])

artifacts = [
    "models/tuned_best_model.joblib",
    "models/calibration.json",
    "data/processed/hourly_traffic.parquet",
]

installed = []

try:
    for name in artifacts:
        target = root / name

        for parent in target.parents:
            if parent == root:
                break
            if parent.is_symlink():
                raise RuntimeError(
                    f"Symlink destination directory: {parent}"
                )

        if target.exists() or target.is_symlink():
            raise FileExistsError(target)

    for name in artifacts:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)

        with (source / name).open("rb") as src:
            with target.open("xb") as dst:
                installed.append(target)
                shutil.copyfileobj(src, dst)

        print(f"PASS: Installed {name}")

except BaseException:
    for target in reversed(installed):
        target.unlink(missing_ok=True)
    raise

print("PASS: All runtime artifacts installed")
PY

echo
echo "========================================"
echo "Runtime artifact setup complete"
echo "========================================"
echo
echo "Dataset attribution: DATA_LICENSE.md"
echo "Artifact documentation: ARTIFACTS.md"
echo
echo "Next step:"
echo "  docker compose up --build -d --wait"
echo
echo "API:       http://localhost:8000/docs"
echo "Dashboard: http://localhost:8501"
