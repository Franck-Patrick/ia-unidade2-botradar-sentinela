import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2] / "projeto1_bots"
sys.path.insert(0, str(RAIZ))
