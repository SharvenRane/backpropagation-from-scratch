import os
import sys

# Make the repository root importable so that ``import src`` works when pytest
# is invoked from the project directory.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
