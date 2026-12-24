"""Runs pandas on all cores, with the same results.

    import turbopan
    turbopan.install()
"""
from .pandas import install, installed, reset_stats, stats, uninstall

__version__ = "0.1.0"
__all__ = ["install", "installed", "reset_stats", "stats", "uninstall"]
