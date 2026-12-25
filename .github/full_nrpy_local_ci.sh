#!/bin/bash

# Full local CI for NRPyPN. Run from the NRPyPN repository root.
# This script installs packages into the active Python environment. Executing a
# PN module writes its reference results to nrpypn/tests/ when that file is missing.

# Exit immediately if a command exits with a non-zero status, except in specific cases
set -e

# Function to handle each test step
run_test_step() {
  local step_name="$1"
  local command="$2"
  local failure_message="$3"

  echo "-={ Step $step_counter: $step_name }=-"
  if ! eval "$command"; then
    failed_tests+=("$failure_message in $python_file")
  fi
  ((step_counter++))
}

# Display Python version
python_version=$(python --version 2>&1)
echo "Python version: $python_version"

# Install dependencies
echo "Installing dependencies..."
python -m pip install --upgrade pip
pip install -U -r requirements.txt
pip install -U black isort mypy pylint pydocstyle darglint setuptools
echo "Dependencies installed."

# Display SymPy version
echo "Running CI tests with SymPy version = $(isympy --version)"

# Initialize array to store failed tests
failed_tests=()

# List the NRPyPN Python files: root scripts, the nrpypn package, and tools/.
# Hidden directories, stored reference results in nrpypn/tests/, and any nested
# NRPy checkout are excluded.
echo "Locating Python files..."
{
  find . -maxdepth 1 -type f -name '*.py'
  find ./nrpypn ./tools -type f -name '*.py' ! -name '__init__.py' ! -path '*/tests/*' ! -path '*/.*'
} | sort > python_files.txt

# Count total number of Python files
total_files=$(wc -l < python_files.txt)
echo "Found $total_files Python file(s) to analyze."

# Initialize file counter
file_counter=1

# Loop through each Python file
while IFS= read -r python_file; do
  echo ""

  # Initialize step counter for each file
  step_counter=1

  echo "-={ $python_file : file $file_counter of $total_files for static analysis }=-"

  # Run doctests and the module checks, except for root scripts such as setup.py
  if [[ ! $python_file =~ ^./[^/]*\.py ]]; then
    run_test_step "Doctests" "PYTHONPATH=.:$PYTHONPATH python \"$python_file\"" "doctests"
  fi

  # Conditional static analysis for specific Python versions
  if [[ "$python_version" != *"3.6.7"* && "$python_version" != *"3.7.13"* && "$python_version" != *"3.8.18"* ]]; then
    # Step: black
    run_test_step "black" "black --check \"$python_file\"" "black"

    # Step: isort
    run_test_step "isort" "isort --check-only \"$python_file\"" "isort"

    # Step: mypy
    run_test_step "mypy" "PYTHONPATH=.:$PYTHONPATH mypy --strict --pretty --allow-untyped-calls \"$python_file\"" "mypy"
  fi

  # Step: pylint
  echo "-={ Step $step_counter: pylint }=-"
  if [[ "$python_version" == *"3.6.7"* || "$python_version" == *"3.7.13"* ]]; then
    pylint_rcfile=".pylintrc_python36"
  else
    pylint_rcfile=".pylintrc"
  fi

  # Run pylint and capture the output, prevent 'set -e' from exiting on failure
  pylint_output=$(PYTHONPATH=.:$PYTHONPATH pylint --rcfile="$pylint_rcfile" "$python_file" 2>&1 || true)

  # Extract the Pylint score by searching for "rated at" and extracting the number before "/10"
  pylint_score=$(echo "$pylint_output" | grep "rated at" | grep -Eo '[0-9]+\.[0-9]+' | head -1 || echo "0")

  echo "Pylint score is $pylint_score"

  if (( $(echo "$pylint_score < 9.91" | bc -l) )); then
    echo "$pylint_output"
    echo "Pylint score is below 9.91, failing..."
    failed_tests+=("pylint in $python_file")
  fi
  ((step_counter++))

  # Step: pydocstyle
  run_test_step "pydocstyle" "pydocstyle \"$python_file\"" "pydocstyle"

  # Step: darglint
  run_test_step "darglint" "darglint -v 2 \"$python_file\"" "darglint"

  # Increment file counter
  ((file_counter++))

done < python_files.txt

# Remove temporary file
rm python_files.txt

# Exit with failure if any tests failed
if [ ${#failed_tests[@]} -ne 0 ]; then
  echo ""
  echo "The following tests failed: ${failed_tests[*]}"
  exit 1
fi

echo ""
echo "All static analysis tests passed successfully."

# Compare tangential and radial momenta for the stored physical cases.
# test_results_against_trusted() checks finiteness directly; keep evaluate_finite
# here as an independent finite-output guard.
echo ""
echo "Running the physical-case momentum regression..."
PYTHONPATH=.:$PYTHONPATH python - <<'PYEOF'
from math import isfinite
from unittest.mock import patch

import nrpypn.eval_p_t_and_p_r as evaluation

evaluate = evaluation.eval__P_t__and__P_r


def evaluate_finite(*args, **kwargs):
    momenta = evaluate(*args, **kwargs)
    if not all(isfinite(value) for value in momenta):
        raise ValueError("Physical-case momenta must be finite")
    return momenta


with patch.object(evaluation, "eval__P_t__and__P_r", evaluate_finite):
    evaluation.test_results_against_trusted()
PYEOF

# Evaluate momenta for an equal-mass, nonspinning binary at separation 12
echo ""
echo "Running the command-line example..."
PYTHONPATH=.:$PYTHONPATH python -m nrpypn.quasicirc 1 12 0 0 0 0 0 0

echo ""
echo "The physical-case momentum regression and the command-line example ran successfully."
