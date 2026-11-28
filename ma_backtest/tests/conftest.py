"""Force a non-interactive matplotlib backend BEFORE anything draws, so the
test suite never tries to open a window."""

import matplotlib

matplotlib.use("Agg")
