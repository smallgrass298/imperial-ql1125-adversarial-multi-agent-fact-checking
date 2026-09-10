from dataclasses import asdict, dataclass
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
DATA_DIR = PACKAGE / "data"
P_DIR = PACKAGE / "shared_p"
ROLLOUT_DIR = PACKAGE / "rollouts"
ARTIFACT_DIR = PACKAGE / "artifacts"
LOG_DIR = PACKAGE / "logs"

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
P_ACTIONS = ("P-DIRECT", "P-DECOMPOSE")
A_ACTIONS = ("A-ACCEPT", "A-LABEL-CHALLENGE", "A-EVIDENCE-CHALLENGE")
SPLIT_SIZES = {"train": 120, "valid": 60, "test": 100}
SPLIT_FILES = {
    "train": "train.jsonl",
    "valid": "paper_dev.jsonl",
    "test": "paper_test.jsonl",
}
SOURCE_SIZES = {
    "train.jsonl": 33_024_303,
    "paper_dev.jsonl": 2_168_767,
    "paper_test.jsonl": 2_181_168,
}
POOL_SIZE = 30
BASE_SEED = 260904
FEATURE_DIM = 160
RIDGE_ALPHA = 8.0
OOF_FOLDS = 5
P_MARGINS = (0.0, 0.05, 0.10, 0.20)
A_MARGINS = (0.0, 0.05, 0.10, 0.20, 0.35)
# Names retained by the shared PAJ analysis implementation.
P_SWITCH_MARGINS = P_MARGINS
A_ACTIVE_MARGINS = A_MARGINS
P_CACHE_DIR = P_DIR
JUDGE_MARGIN = 0.25

TRAIN_SHARDS = 4
VALID_SHARDS = 2
TEST_SHARDS = 2
P_MAX_TOKENS = 220
P_RETRY_TOKENS = 160
A_MAX_TOKENS = 260
A_RETRY_TOKENS = 200
J_MAX_TOKENS = 120
MAX_TASK_LOSS = 0.005
MIN_ACTIVE_OVERRIDE_PRECISION = 0.65
MIN_ACTION_SHARE = 0.05

# These utilities match the final PAJ definition. They define the objective;
# the contextual value models and action margins are fitted on FEVER train.
@dataclass(frozen=True)
class LinearPayoffWeights:
    p_own_label_correct: float = 1.00
    p_final_task_value: float = 0.75
    p_correct_overturn_penalty: float = 0.35
    p_token_k_penalty: float = 0.06
    a_realised_contribution: float = 2.00
    a_final_label_correct: float = 0.25
    a_harm_penalty: float = 0.80
    a_active_cost: float = 0.10
    a_unproductive_active_penalty: float = 0.15
    a_correct_accept: float = 0.25
    a_wrong_accept_penalty: float = 0.25
    a_token_k_penalty: float = 0.06
    shared_label_correct: float = 1.50
    shared_evidence_f1: float = 0.50
    shared_fever: float = 0.75
    shared_token_k_penalty: float = 0.10
    task_label_correct: float = 1.00
    task_evidence_f1: float = 0.40
    task_fever: float = 0.70

    def to_dict(self):
        return {key: float(value) for key, value in asdict(self).items()}


PAYOFFS = LinearPayoffWeights()
