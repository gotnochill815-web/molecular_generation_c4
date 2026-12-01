import os
import os
from pathlib import Path

MODEL_NAME = "harindhar10/OLMo-7B-fsdp-Pubchem-2.5M-1epochs-eos"

MODEL_NAME = "harindhar10/OLMo-7B-fsdp-Pubchem-2.5M-1epochs-eos"

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = Path(os.environ.get("OLMO_MODEL_PATH", "/home/intern1/demo/demo_model"))

REFERENCE_DATASET_PATH = (
    PROJECT_DIR / "data" / "guacamol_train_val.csv"
)

SMILES_COLUMN = "smiles"

OUTPUT_DIR = PROJECT_DIR / "outputs"
LOG_DIR = PROJECT_DIR / "logs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# MODEL CONFIGURATION
# ==========================================

TRUST_REMOTE_CODE = True
TORCH_DTYPE = "float16"
DEVICE_MAP = "auto"


# ==========================================
# GENERATION CONFIGURATION
# ==========================================

N_GENERATIONS = 10000
TEMPERATURE = 1.0
MAX_NEW_TOKENS = 256

DO_SAMPLE = True
USE_CACHE = True


# ==========================================
# TOKEN FREQUENCY
# ==========================================

EXPECTED_REFERENCE_ROWS = 1339294

TOKEN_DISTRIBUTION_FILE = (
    OUTPUT_DIR / "first_token_distribution.npz"
)

TOKEN_SUMMARY_FILE = (
    OUTPUT_DIR / "first_token_summary.json"
)


# ==========================================
# EVALUATION CONFIGURATION
# ==========================================

KL_REFERENCE_SAMPLE_SIZE = 10000

MORGAN_RADIUS = 2
MORGAN_NBITS = 4096

N_TANIMOTO_PAIRS = 10000

RANDOM_SEED = None


# ==========================================
# OUTPUT FILES
# ==========================================

GENERATED_FILE = OUTPUT_DIR / "generated_10k.smi"
VALID_FILE = OUTPUT_DIR / "valid_10k.smi"
METRICS_FILE = OUTPUT_DIR / "metrics.json"
