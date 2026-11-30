"""Defaults shared by the command line and its runtime implementations."""

DEFAULT_MAX_FILE_BYTES = 64 * 1024
DEFAULT_MAX_FILES = 24

ABHI_MERGE_STRATEGIES = (
    "contradict",
    "last_write_wins",
    "prefer_left",
    "prefer_right",
)
