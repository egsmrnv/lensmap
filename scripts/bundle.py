"""Package project sources, compiled UI and CLI wheel without user media or run data."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs" / "dist"


def build():
    wheel = OUTPUT / "lensmap_local-0.2.3-py3-none-any.whl"
    if not wheel.is_file() or not (ROOT / "frontend/dist/index.html").is_file():
        raise SystemExit("Build the web UI and the CLI wheel first. See README.md.")
    files = [
        ROOT / s
        for s in (
            "LICENSE",
            "README.md",
            "requirements.txt",
            "pyproject.toml",
            "Dockerfile",
            ".dockerignore",
            "frontend/index.html",
            "frontend/package.json",
            "frontend/package-lock.json",
            "frontend/vite.config.ts",
            "frontend/tsconfig.json",
            "scripts/bundle.py",
            "scripts/review_sigma14.py",
            "scripts/review_optics.py",
            "docs/sigma14-review.csv",
            "lensmap/reference.html",
            "docs/video.md",
            "docs/tested-versions.txt",
            "frontend/dist/index.html",
        )
    ]
    for pattern in (
        "lensmap/*.py",
        "tests/test_*.py",
        "frontend/src/*.ts",
        "frontend/src/*.tsx",
        "frontend/src/*.css",
        "frontend/tests/*.mjs",
        "frontend/dist/assets/*.js",
        "frontend/dist/assets/*.css",
    ):
        files.extend(sorted(ROOT.glob(pattern)))
    destination = OUTPUT / "LensMap-0.2.3.zip"
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for f in files + [wheel]:
            archive.write(f, Path("LensMap") / f.relative_to(ROOT))
    print(destination)


if __name__ == "__main__":
    build()
