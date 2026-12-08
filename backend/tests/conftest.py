import os
import sys
import tempfile

# Make `import main` / `import database` work regardless of where pytest runs from.
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

# database.py opens sqlite:///./nocode_cv.db relative to the CWD — move to a
# throwaway directory so tests never touch the real project database.
os.chdir(tempfile.mkdtemp(prefix="nocodecv_test_"))
