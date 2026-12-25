# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the extension zip into dist/.

    python build.py --blender /path/to/blender         release build
    python build.py --blender /path/to/blender --dev   allows unfilled placeholders

Runs with plain Python 3.10+; Blender is used to validate and pack.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "hybrid_cloth"
# Split so that filling them in across the repository leaves this file alone.
PLACEHOLDERS = {"@@" + "AUTHOR@@": "Development Build", "@@" + "REPO@@": "https://example.com/"}
RELEASE_FILES = [ROOT / name for name in ("README.md", "README.zh-TW.md", "NOTICE", "LICENSE")]
REQUIRED = ["__init__.py", "apply_pc2.py", "blender_backend.py", "blender_manifest.toml",
            "cli.py", "extract.py", "hybrid.py", "materials.py", "zozo_backend.py", "zozo_worker.py"]


def find_placeholders():
    found = []
    for path in [*PACKAGE.rglob("*"), *RELEASE_FILES]:
        if not path.is_file() or path.suffix not in {".py", ".toml", ".md", ""}:
            continue
        text = path.read_text(encoding="utf-8")
        found += [f"{path.relative_to(ROOT)}: {mark}" for mark in PLACEHOLDERS if mark in text]
    return found


def blender_command(blender, *arguments):
    result = subprocess.run([blender, "--command", "extension", *arguments], text=True,
                            encoding="utf-8", errors="replace", capture_output=True)
    print((result.stdout + result.stderr).strip())
    if result.returncode:
        sys.exit("Blender reported an error")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blender", default=os.environ.get("BLENDER") or shutil.which("blender"))
    parser.add_argument("--dev", action="store_true", help="fill placeholders with dummy values")
    args = parser.parse_args()
    if not args.blender:
        sys.exit("Blender not found; pass --blender")
    missing = [name for name in REQUIRED if not (PACKAGE / name).is_file()]
    if missing:
        sys.exit("Missing files: " + ", ".join(missing))
    placeholders = find_placeholders()
    if placeholders and not args.dev:
        sys.exit("Fill in these placeholders first:\n  " + "\n  ".join(placeholders))

    output = ROOT / "dist"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        stage = Path(temporary) / PACKAGE.name
        shutil.copytree(PACKAGE, stage, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("LICENSE", "NOTICE"):
            shutil.copy(ROOT / name, stage / name)
        if args.dev:
            manifest = stage / "blender_manifest.toml"
            text = manifest.read_text(encoding="utf-8")
            for mark, value in PLACEHOLDERS.items():
                text = text.replace(mark, value)
            manifest.write_text(text, encoding="utf-8")
        blender_command(args.blender, "validate", str(stage))
        blender_command(args.blender, "build", "--source-dir", str(stage), "--output-dir", str(output))
        for package in output.glob("*.zip"):
            blender_command(args.blender, "validate", str(package))


if __name__ == "__main__":
    main()
