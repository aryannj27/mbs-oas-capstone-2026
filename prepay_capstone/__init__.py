"""MBS OAS capstone -- prepayment-modeling topic (Aryan Jha).

Extension package on top of the unchanged HW3 machine in ../hw3_baseline (imported, never edited).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HW3 = ROOT / "hw3_baseline"
if str(HW3) not in sys.path:
    sys.path.insert(0, str(HW3))
