"""Phase 1 automated validation tests for ECHOES project structure and configs."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for path in (SRC_DIR, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import check_environment  # noqa: E402
from echoes.utils.config import (  # noqa: E402
    EXPECTED_OBSERVATION_CATEGORIES,
    REQUIRED_CONFIG_FILES,
    validate_project_configs,
)

REQUIRED_PACKAGES: tuple[str, ...] = (
    "src/echoes",
    "src/echoes/ingestion",
    "src/echoes/preprocessing",
    "src/echoes/augmentation",
    "src/echoes/audio",
    "src/echoes/vision",
    "src/echoes/fusion",
    "src/echoes/open_set",
    "src/echoes/self_supervised",
    "src/echoes/clustering",
    "src/echoes/ecology",
    "src/echoes/investigation",
    "src/echoes/evaluation",
    "src/echoes/adaption",
    "src/echoes/utils",
    "ghost_population",
    "ghost_population/datasets",
    "ghost_population/preprocessing",
    "ghost_population/models",
    "ghost_population/inference",
    "ghost_population/optimization",
    "ghost_population/evaluation",
)

REQUIRED_DOCS: tuple[str, ...] = (
    "README.md",
    ".env.example",
    ".gitignore",
    "requirements.txt",
    "docs/PROJECT_OVERVIEW.md",
    "docs/IMPLEMENTATION_ROADMAP.md",
    "docs/REQUIREMENT_TRACEABILITY.md",
    "docs/ADAPTION_AI_PLAN.md",
    "docs/DATASET_STRATEGY.md",
)


def test_required_directories_exist() -> None:
    result = check_environment.verify_directories(PROJECT_ROOT)
    assert result["all_present"], f"Missing directories: {result['missing']}"


def test_required_package_init_files_exist() -> None:
    missing = [
        pkg for pkg in REQUIRED_PACKAGES if not (PROJECT_ROOT / pkg / "__init__.py").is_file()
    ]
    assert not missing, f"Missing __init__.py in: {missing}"


def test_required_docs_and_meta_files_exist() -> None:
    missing = [rel for rel in REQUIRED_DOCS if not (PROJECT_ROOT / rel).is_file()]
    assert not missing, f"Missing required files: {missing}"


def test_yaml_configurations_valid() -> None:
    configs = validate_project_configs(PROJECT_ROOT)
    assert set(configs.keys()) == set(REQUIRED_CONFIG_FILES)

    main_cfg = configs["configs/config.yaml"]
    assert main_cfg["project"]["name"] == "ECHOES"
    assert main_cfg["project"]["random_seed"] == 42
    assert tuple(main_cfg["taxonomy_and_decisions"]["allowed_observation_categories"]) == (
        EXPECTED_OBSERVATION_CATEGORIES
    )
    assert main_cfg["taxonomy_and_decisions"]["allow_automatic_new_species_claim"] is False

    species_cfg = configs["configs/species.yaml"]
    assert isinstance(species_cfg["species"], list)
    known_ids = set(species_cfg.get("known_species_ids", []))
    unfamiliar_ids = set(species_cfg.get("holdout_unfamiliar_species_ids", []))
    assert known_ids.isdisjoint(unfamiliar_ids)


def test_gitignore_excludes_sensitive_and_large_paths() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".venv/", ".env", "datasets/raw/**", "models/trained/**", "logs/"):
        assert pattern in gitignore, f"Missing .gitignore pattern: {pattern}"


def test_environment_check_runs_and_writes_report(tmp_path: Path) -> None:
    # Verify non-mutating check logic and report structure against actual workspace
    report = check_environment.run_environment_check(PROJECT_ROOT, write_report=True)
    assert report["overall_status"] == "PASS"
    assert report["dependencies"]["all_installed"] is True

    report_file = PROJECT_ROOT / "reports" / "environment_report.json"
    assert report_file.is_file()
    parsed = json.loads(report_file.read_text(encoding="utf-8"))
    assert parsed["overall_status"] == "PASS"
