"""Lets the tests import `rl` and the step scripts when run from the project root:
python -m pytest -q
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))