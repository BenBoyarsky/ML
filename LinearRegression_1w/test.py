import sys
from pathlib import Path

ml_folder = Path(__file__).resolve().parent.parent

print("Before:", sys.path[0])
sys.path.insert(0, str(ml_folder))
print("After: ", sys.path[0])