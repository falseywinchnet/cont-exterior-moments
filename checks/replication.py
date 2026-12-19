"""Separate seed block set after selecting the exact polarized implementation."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from checks.frozen import panels,strips
import engine

if __name__=='__main__':
    lib=engine.load()
    panels(lib,seed=8193573,stem='confirmation-',count=32)
    strips(lib,seed=9267051,stem='confirmation-',count=32)
