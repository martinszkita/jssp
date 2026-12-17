"""Global configuration for Option 4: Neuro-Symbolic Job Shop Scheduling (JSSP)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
DATASET_ROOT = WORKSPACE_ROOT / "jsp-instances-main" / "jsp-instances-main"
CLASSICAL_JSON = DATASET_ROOT / "classical.json"
TA_DIR = DATASET_ROOT / "ta"
DMU_DIR = DATASET_ROOT / "dmu"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
DATA_CACHE_DIR = OUTPUT_DIR / "data_cache"
MODEL_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"
DELIVERABLES_DIR = PROJECT_ROOT / "deliverables"

for d in [OUTPUT_DIR, DATA_CACHE_DIR, MODEL_DIR, RESULTS_DIR, FIGURES_DIR, DELIVERABLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42

# Stratified split indices within each 10-instance size block (0-indexed: 0..9)
# 60% train (0..5), 20% val (6..7), 20% test (8..9) -> strict zero leakage
TRAIN_BLOCK_INDICES = [0, 1, 2, 3, 4, 5]
VAL_BLOCK_INDICES = [6, 7]
TEST_BLOCK_INDICES = [8, 9]

# Default time budgets (seconds) for industrial real-time & tactical scheduling
BENCHMARK_TIME_BUDGETS = [1.0, 2.0, 5.0]
EXTENDED_TIME_BUDGET = 10.0

# Industrial economic parameters (for Ch. 1, 4, 5 managerial & ROI analysis)
# High-mix low-volume CNC / precision manufacturing shop-floor parameters
HOURLY_SHOP_OVERHEAD_USD = 850.0      # Factory fixed operating cost per makespan hour ($/hr)
MACHINE_IDLE_PENALTY_USD = 45.0       # Opportunity cost per idle machine-hour ($/hr)
TIME_UNIT_MINUTES = 1.0               # 1 JSSP processing-time unit = 1 minute
SCHEDULES_PER_YEAR = 250              # Daily re-scheduling across 250 working days/year
