import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
sys.path.insert(0, ".")

from config.settings import settings
from src.features import build_all_features
from src.targets import attach_targets_to_features
from src.utils import build_master

print("features…")
n = build_all_features(force=True)
print("features done", n)

print("targets…")
n = attach_targets_to_features(force=True)
print("targets done", n)

print("master…")
m = build_master()
print(f"master rows={len(m):,} tickers={m['ticker'].nunique()} -> {settings.MASTER_PARQUET}")
