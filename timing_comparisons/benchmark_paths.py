"""Locate shared validation modules, model cards and local timing outputs."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parent / "validation_limits"
CARDS = VALIDATION / "cards"
OUTPUT = HERE / "outputs" / "inference"

# Validation scripts use sibling imports such as 'from locations import ...'.
sys.path.insert(1, str(VALIDATION))
