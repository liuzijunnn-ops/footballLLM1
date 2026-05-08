#!/usr/bin/env bash
# =============================================================================
#  setup_env.sh
#  One-shot conda environment bootstrap for the footballLLM project.
#
#  Usage:
#      bash setup_env.sh                 # create env "footballllm" then install
#      bash setup_env.sh --name myenv    # custom env name
#      bash setup_env.sh --update        # reinstall pip deps in existing env
#
#  Tested on macOS (Apple Silicon + Intel) and Linux x86_64.
#  Python 3.11 + pinned versions; no transitive conflicts at the time of
#  authoring. If you change a pin, re-run with --update.
# =============================================================================
set -euo pipefail

ENV_NAME="footballllm"
PY_VERSION="3.11"
ACTION="install"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name)   ENV_NAME="$2"; shift 2;;
        --update) ACTION="update";   shift;;
        -h|--help)
            grep -E '^# ' "$0" | sed 's/^# //'
            exit 0;;
        *) echo "Unknown arg: $1"; exit 1;;
    esac
done

# ---------------------------------------------------------------------------
# 0. sanity checks
# ---------------------------------------------------------------------------
if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda not found. Install Miniconda first:"
    echo "  https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# Make 'conda activate' work inside this script.
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

# ---------------------------------------------------------------------------
# 1. create or reuse env
# ---------------------------------------------------------------------------
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[setup_env] env '${ENV_NAME}' already exists -> reusing"
else
    echo "[setup_env] creating conda env '${ENV_NAME}' (python=${PY_VERSION})"
    conda create -y -n "${ENV_NAME}" "python=${PY_VERSION}" pip
fi

conda activate "${ENV_NAME}"
python -m pip install --upgrade "pip==24.2" "setuptools==75.1.0" "wheel==0.44.0"

# ---------------------------------------------------------------------------
# 2. pinned dependencies
#    Pins chosen so that the joint resolve has no conflicts:
#      - numpy 1.26.x   (xgboost, shap, ctgan all happy)
#      - scipy 1.13.x   (pyGAM requires scipy < 1.14)
#      - sklearn 1.5.x  (works with shap 0.46)
#      - torch 2.3.x    (ctgan 0.10 supports it; CPU wheel; M-series ok)
# ---------------------------------------------------------------------------
PIP_PKGS=(
  # core scientific
  "numpy==1.26.4"
  "pandas==2.2.2"
  "scipy==1.13.1"
  "scikit-learn==1.5.1"
  "matplotlib==3.9.2"
  "seaborn==0.13.2"

  # gradient boosting + explainability
  "xgboost==2.1.1"
  "shap==0.46.0"

  # synthetic baseline (TVAE lives here)
  "torch==2.3.1"
  "ctgan==0.10.2"

  # statistical modelling for early-stop GAM
  # 0.12.0 is the version used by Yamaguchi et al. (2025) and is compatible
  # with scipy 1.13.x, unlike 0.9.x which pins scipy < 1.12.
  "pygam==0.12.0"

  # llm clients (only one is required at runtime; both pinned for reproducibility)
  "anthropic==0.39.0"
  "openai==1.51.0"

  # config / IO / templating
  "pyyaml==6.0.2"
  "jinja2==3.1.4"
  "tqdm==4.66.5"

  # dev/test
  "pytest==8.3.3"
  "ruff==0.6.9"
)

if [[ "${ACTION}" == "update" ]]; then
    echo "[setup_env] updating pip deps"
    pip install --upgrade --force-reinstall "${PIP_PKGS[@]}"
else
    echo "[setup_env] installing pinned pip deps"
    pip install "${PIP_PKGS[@]}"
fi

# ---------------------------------------------------------------------------
# 3. install the project itself in editable mode
# ---------------------------------------------------------------------------
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pip install -e "${PROJECT_ROOT}"

# ---------------------------------------------------------------------------
# 4. quick sanity import
# ---------------------------------------------------------------------------
python - <<'PY'
import importlib, sys
mods = ["numpy","pandas","scipy","sklearn","xgboost","shap","torch",
        "ctgan","pygam","anthropic","yaml","jinja2","footballllm"]
for m in mods:
    importlib.import_module(m)
print("[setup_env] import sanity OK ->", sys.version.split()[0])
PY

echo "
[setup_env] done.

  conda activate ${ENV_NAME}

  # then run the pipeline:
  python scripts/01_prepare_data.py
  python scripts/02_train_baseline.py
  python scripts/03_run_loop.py --rounds 6
"
