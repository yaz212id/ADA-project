#!/usr/bin/env bash
# One command installs the environment and runs the whole project:
#
#     bash run.sh            every step, then the results (about 30 minutes)
#     bash run.sh --fast     reuse the settings already chosen on validation (about 7 minutes)
#     bash run.sh --from 2   any option of main.py is passed on (here: skip the download)
#
# The first time, it creates the virtual environment .venv and installs the pinned
# packages (a few minutes); later runs reuse it. It stops at the first error.
set -e
cd "$(dirname "$0")"    # work from the repository root, wherever the script is called from
export PYTHONDONTWRITEBYTECODE=1    # no __pycache__ folders in the project

# 1. Python 3.13: the version the results were produced with
PYTHON=""
for candidate in python3.13 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 \
        && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 13))' 2>/dev/null; then
        PYTHON=$(command -v "$candidate")
        break
    fi
done
if [ -z "$PYTHON" ]; then
    echo "Python 3.13 was not found. Install it from https://www.python.org/downloads/ and run again."
    exit 1
fi

# 2. Create the environment the first time, then reuse it
QUIET="--quiet"
if [ ! -x .venv/bin/python ]; then
    echo "Creating the virtual environment .venv with $("$PYTHON" --version) ..."
    "$PYTHON" -m venv .venv
    QUIET=""    # show pip's progress during the long first installation
fi
if ! .venv/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 13))'; then
    echo ".venv was made with $(.venv/bin/python --version), not Python 3.13: delete the .venv folder and run again."
    exit 1
fi

# 3. Install the pinned packages (a few minutes the first time, seconds afterwards)
echo "Installing the packages from requirements.txt ..."
if ! .venv/bin/python -m pip install --disable-pip-version-check $QUIET -r requirements.txt; then
    echo "The packages could not be installed: check the internet connection and run again."
    exit 1
fi

# 4. Step 1 downloads the prices with a free EIA API key (see the README)
if [ -z "$EIA_API_KEY" ] && ! grep -Eq '^(export )?EIA_API_KEY=' .env 2>/dev/null; then
    echo "No EIA API key found. Create a file named .env in this folder with the line"
    echo "    EIA_API_KEY=your_key_here"
    echo "(a free key: https://www.eia.gov/opendata/register.php), then run again."
    exit 1
fi

# 5. Every step of the project; main.py ends by printing the results
.venv/bin/python main.py "$@"

echo
echo "Figures: results/figures/    Tables: results/tables/"
echo "To open the report:"
echo "    source .venv/bin/activate"
echo "    jupyter notebook notebooks/report.ipynb"
