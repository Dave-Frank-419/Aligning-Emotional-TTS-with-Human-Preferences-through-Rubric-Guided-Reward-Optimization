"""Resolve numeric evidence independently of the checked-out program sources."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
root = os.environ.get("EMPHASIS_PROJECT_ROOT")
if not root or not Path(root).is_absolute():
    raise ValueError("EMPHASIS_PROJECT_ROOT must name the absolute BachelorThesis evidence directory.")
PROJECT = Path(root).resolve(strict=True)
EXPERIMENTS = PROJECT / "CodexExperiments"
STEP3 = EXPERIMENTS / "emphasis_long_step3_20261204"
SCORING = STEP3 / "scoring"
REVISION = SCORING / "revision_one_visit"
