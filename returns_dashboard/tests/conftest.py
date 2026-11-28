"""Test setup: force a non-interactive matplotlib backend BEFORE anything draws,
so the test suite never tries to open a window (CI servers have no display)."""

import matplotlib

matplotlib.use("Agg")
