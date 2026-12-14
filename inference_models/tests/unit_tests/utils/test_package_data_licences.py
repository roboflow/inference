import fnmatch
import tomllib
from pathlib import Path
from typing import List

PROJECT_DIR = Path(__file__).resolve().parents[3]
PACKAGE_ROOT = PROJECT_DIR / "inference_models"
LICENCE_FILE_NAMES = ("LICENSE*", "NOTICE*", "COPYING*")


def _package_data_patterns() -> List[str]:
    with (PROJECT_DIR / "pyproject.toml").open("rb") as pyproject_file:
        pyproject = tomllib.load(pyproject_file)
    return pyproject["tool"]["setuptools"]["package-data"]["inference_models"]


def _matches_package_data_pattern(relative_path: str, pattern: str) -> bool:
    path_segments = relative_path.split("/")
    pattern_segments = pattern.split("/")
    return len(path_segments) == len(pattern_segments) and all(
        fnmatch.fnmatchcase(segment, pattern_segment)
        for segment, pattern_segment in zip(path_segments, pattern_segments)
    )


def test_package_data_matcher_accepts_path_at_pattern_depth() -> None:
    assert _matches_package_data_pattern(
        "models/yolov8/LICENSE.txt", "models/*/LICENSE*"
    )


def test_package_data_matcher_rejects_path_deeper_than_pattern() -> None:
    assert not _matches_package_data_pattern(
        "models/perception_encoder/vision_encoder/LICENSE.code.txt",
        "models/*/LICENSE*",
    )


def test_every_licence_file_in_package_is_shipped_as_package_data() -> None:
    licence_files = sorted(
        path.relative_to(PACKAGE_ROOT).as_posix()
        for path in PACKAGE_ROOT.rglob("*")
        if path.is_file()
        and any(fnmatch.fnmatchcase(path.name, name) for name in LICENCE_FILE_NAMES)
    )
    patterns = _package_data_patterns()

    assert licence_files, "Expected licence files inside the inference_models package"
    unshipped = [
        relative_path
        for relative_path in licence_files
        if not any(
            _matches_package_data_pattern(relative_path, pattern)
            for pattern in patterns
        )
    ]
    assert unshipped == [], "Licence files missing from package-data patterns"
