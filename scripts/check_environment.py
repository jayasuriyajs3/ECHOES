"""Phase 1 environment and project integrity verification script for ECHOES."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from echoes.utils.config import REQUIRED_CONFIG_FILES, validate_project_configs  # noqa: E402

REQUIRED_DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("pyyaml", "yaml"),
    ("python-dotenv", "dotenv"),
    ("tqdm", "tqdm"),
    ("requests", "requests"),
    ("psutil", "psutil"),
    ("pillow", "PIL"),
    ("pytest", "pytest"),
    ("pypdf", "pypdf"),
)

REQUIRED_DIRECTORIES: tuple[str, ...] = (
    "references",
    "datasets/raw/audio",
    "datasets/raw/images",
    "datasets/raw/noise",
    "datasets/raw/soundscapes",
    "datasets/raw/ecological",
    "datasets/interim",
    "datasets/processed",
    "datasets/synthetic",
    "datasets/adaption/input",
    "datasets/adaption/output",
    "datasets/splits",
    "datasets/metadata",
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
    "ghost_population/datasets",
    "ghost_population/preprocessing",
    "ghost_population/models",
    "ghost_population/inference",
    "ghost_population/optimization",
    "ghost_population/evaluation",
    "ghost_population/outputs",
    "models/pretrained",
    "models/trained",
    "models/checkpoints",
    "configs",
    "scripts",
    "notebooks",
    "experiments",
    "tests",
    "logs",
    "reports",
    "docs",
    "backend",
    "frontend",
)


def _run_cmd(cmd: list[str]) -> str | None:
    """Run a lightweight command and return stripped stdout if successful."""
    executable = shutil.which(cmd[0]) or cmd[0]
    try:
        completed = subprocess.run(
            [executable, *cmd[1:]],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        output = (completed.stdout or completed.stderr).strip()
        return output if completed.returncode == 0 and output else None
    except (OSError, subprocess.SubprocessError):
        return None


def _detect_cpu_model() -> str:
    """Detect human-readable CPU model string."""
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        except OSError:
            pass
    return platform.processor() or "Unknown"


def _detect_nvidia_gpu() -> dict[str, Any]:
    """Query nvidia-smi for GPU hardware and driver details without heavy ML libs."""
    smi_out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if not smi_out:
        return {"available": False, "gpus": [], "cuda_driver_version": None}

    gpus: list[dict[str, Any]] = []
    for line in smi_out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append(
                {
                    "name": parts[0],
                    "memory_total_mib": int(parts[1]) if parts[1].isdigit() else parts[1],
                    "driver_version": parts[2],
                }
            )

    full_smi = _run_cmd(["nvidia-smi"])
    cuda_ver = None
    if full_smi:
        import re

        match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9.]+)", full_smi)
        if match:
            cuda_ver = match.group(1)

    return {
        "available": len(gpus) > 0,
        "gpus": gpus,
        "cuda_driver_version": cuda_ver,
    }


def collect_system_specs() -> dict[str, Any]:
    """Collect OS, CPU, RAM, GPU, storage, and toolchain specifications."""
    import psutil

    vm = psutil.virtual_memory()
    workspace_usage = shutil.disk_usage(PROJECT_ROOT)

    disks: list[dict[str, Any]] = []
    for part in psutil.disk_partitions(all=False):
        try:
            usage = psutil.disk_usage(part.mountpoint)
            disks.append(
                {
                    "device": part.device,
                    "mountpoint": part.mountpoint,
                    "fstype": part.fstype,
                    "total_gb": round(usage.total / (1024**3), 2),
                    "free_gb": round(usage.free / (1024**3), 2),
                    "used_percent": usage.percent,
                }
            )
        except OSError:
            continue

    return {
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
            "architecture": platform.machine(),
        },
        "cpu": {
            "model": _detect_cpu_model(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
        },
        "memory": {
            "total_gb": round(vm.total / (1024**3), 2),
            "available_gb": round(vm.available / (1024**3), 2),
            "used_percent": vm.percent,
        },
        "gpu": _detect_nvidia_gpu(),
        "storage": {
            "workspace_drive_free_gb": round(workspace_usage.free / (1024**3), 2),
            "workspace_drive_total_gb": round(workspace_usage.total / (1024**3), 2),
            "partitions": disks,
        },
        "toolchain": {
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "pip_version": _run_cmd([sys.executable, "-m", "pip", "--version"]),
            "git_version": _run_cmd(["git", "--version"]),
            "node_version": _run_cmd(["node", "--version"]),
            "npm_version": _run_cmd(["npm", "--version"]),
        },
    }


def verify_virtual_environment(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Verify the project .venv directory and whether execution uses it."""
    venv_dir = project_root / ".venv"
    venv_python = (
        venv_dir / "Scripts" / "python.exe"
        if platform.system() == "Windows"
        else venv_dir / "bin" / "python"
    )
    active_prefix = Path(sys.prefix).resolve()
    expected_prefix = venv_dir.resolve()
    in_venv = sys.prefix != sys.base_prefix
    using_project_venv = active_prefix == expected_prefix

    return {
        "venv_dir_exists": venv_dir.is_dir(),
        "venv_python_exists": venv_python.is_file(),
        "running_inside_any_venv": in_venv,
        "running_inside_project_venv": using_project_venv,
        "sys_prefix": str(active_prefix),
        "expected_venv_prefix": str(expected_prefix),
    }


def verify_dependencies() -> dict[str, Any]:
    """Attempt importing all required Phase 1 dependencies and collect versions."""
    installed: dict[str, str] = {}
    missing: list[str] = []

    for pkg_name, import_name in REQUIRED_DEPENDENCIES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", None)
            if version is None:
                from importlib import metadata

                version = metadata.version(pkg_name)
            installed[pkg_name] = str(version)
        except Exception:
            missing.append(pkg_name)

    return {
        "required_count": len(REQUIRED_DEPENDENCIES),
        "installed_count": len(installed),
        "installed": installed,
        "missing": missing,
        "all_installed": len(missing) == 0,
    }


def verify_directories(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Verify all required ECHOES directories exist."""
    missing_dirs = [
        rel for rel in REQUIRED_DIRECTORIES if not (project_root / rel).is_dir()
    ]
    return {
        "expected_count": len(REQUIRED_DIRECTORIES),
        "present_count": len(REQUIRED_DIRECTORIES) - len(missing_dirs),
        "missing": missing_dirs,
        "all_present": len(missing_dirs) == 0,
    }


def verify_configs(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Validate all YAML configuration files and return status summary."""
    try:
        loaded = validate_project_configs(project_root)
        return {
            "checked_files": list(REQUIRED_CONFIG_FILES),
            "valid": True,
            "error": None,
            "random_seed": loaded["configs/config.yaml"]["project"]["random_seed"],
            "species_count": len(loaded["configs/species.yaml"]["species"]),
        }
    except Exception as exc:
        return {
            "checked_files": list(REQUIRED_CONFIG_FILES),
            "valid": False,
            "error": str(exc),
        }


def run_environment_check(
    project_root: Path = PROJECT_ROOT,
    write_report: bool = True,
) -> dict[str, Any]:
    """Execute all Phase 1 environment and workspace checks."""
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "system": collect_system_specs(),
        "virtual_environment": verify_virtual_environment(project_root),
        "dependencies": verify_dependencies(),
        "directories": verify_directories(project_root),
        "configurations": verify_configs(project_root),
    }

    all_ok = (
        report["virtual_environment"]["venv_dir_exists"]
        and report["virtual_environment"]["running_inside_project_venv"]
        and report["dependencies"]["all_installed"]
        and report["directories"]["all_present"]
        and report["configurations"]["valid"]
    )
    report["overall_status"] = "PASS" if all_ok else "FAIL"

    if write_report:
        report_path = project_root / "reports" / "environment_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

    return report


def _print_report(report: dict[str, Any]) -> None:
    """Print a clean, readable summary of the environment verification report."""
    sys_info = report["system"]
    venv_info = report["virtual_environment"]
    deps_info = report["dependencies"]
    dirs_info = report["directories"]
    cfg_info = report["configurations"]

    print("=" * 68)
    print("ECHOES — Phase 1 Environment & Project Verification")
    print("=" * 68)
    print(f"Project Root : {report['project_root']}")
    print(f"Overall      : {report['overall_status']}")
    print()

    print("[1] System Specifications")
    print(f"  OS           : {sys_info['os']['platform']} ({sys_info['os']['architecture']})")
    print(
        f"  CPU          : {sys_info['cpu']['model']} "
        f"({sys_info['cpu']['physical_cores']} physical / {sys_info['cpu']['logical_cores']} logical cores)"
    )
    print(
        f"  RAM          : {sys_info['memory']['available_gb']} GB available / "
        f"{sys_info['memory']['total_gb']} GB total"
    )
    if sys_info["gpu"]["available"]:
        for idx, gpu in enumerate(sys_info["gpu"]["gpus"]):
            print(
                f"  GPU [{idx}]      : {gpu['name']} | {gpu['memory_total_mib']} MiB | "
                f"Driver {gpu['driver_version']}"
            )
    else:
        print("  GPU          : No NVIDIA GPU detected via nvidia-smi")
    print(
        f"  Storage      : {sys_info['storage']['workspace_drive_free_gb']} GB free / "
        f"{sys_info['storage']['workspace_drive_total_gb']} GB total (workspace drive)"
    )
    print(f"  Python       : {sys_info['toolchain']['python_version']} ({sys_info['toolchain']['python_executable']})")
    print(f"  Pip          : {sys_info['toolchain']['pip_version']}")
    print(f"  Git          : {sys_info['toolchain']['git_version']}")
    print(f"  Node / npm   : {sys_info['toolchain']['node_version']} / {sys_info['toolchain']['npm_version']}")
    print()

    print("[2] Virtual Environment")
    print(f"  .venv exists         : {venv_info['venv_dir_exists']}")
    print(f"  Using project .venv  : {venv_info['running_inside_project_venv']}")
    print()

    print("[3] Dependencies")
    print(
        f"  Installed    : {deps_info['installed_count']}/{deps_info['required_count']}"
    )
    for name, ver in deps_info["installed"].items():
        print(f"    - {name}: {ver}")
    if deps_info["missing"]:
        print(f"  MISSING      : {', '.join(deps_info['missing'])}")
    print()

    print("[4] Directories & Configurations")
    print(f"  Directories  : {dirs_info['present_count']}/{dirs_info['expected_count']} present")
    if dirs_info["missing"]:
        print(f"  Missing dirs : {', '.join(dirs_info['missing'])}")
    print(f"  YAML Configs : {'VALID' if cfg_info['valid'] else 'INVALID'}")
    if cfg_info.get("error"):
        print(f"  Config error : {cfg_info['error']}")
    print("=" * 68)


def main() -> int:
    """CLI entry point for environment verification."""
    # Ensure project root resolves cleanly even if invoked from another cwd
    os.chdir(PROJECT_ROOT)
    report = run_environment_check(PROJECT_ROOT, write_report=True)
    _print_report(report)
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
