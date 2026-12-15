"""Paths and pre-specified settings. Every value here is fixed in PROTOCOL.md; change both together."""
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", r"E:\hf-cache")                 # model downloads on E: (C: is nearly full)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
SHARE_DIR = PROJECT_DIR / "pipeline_share"              # aggregate files only (Claude may read)

PHYSIONET_DIR = Path(r"E:\physionet")
MIMIC_CXR_ROOT = PHYSIONET_DIR / "mimic-cxr" / "2.1.0"            # reports: files/pXX/pSUBJ/sSTUDY.txt
MIMIC_CXR_JPG_ROOT = PHYSIONET_DIR / "mimic-cxr-jpg" / "2.1.0"    # Q1 images (512 px) + tables
TEST_IMAGE_ROOT = PHYSIONET_DIR / "vlm_test_images"                # test-split images (1,024 px)
OUTPUT_DIR = PHYSIONET_DIR / "vlm_outputs"                         # row-level outputs: never shared

METADATA_FILE = MIMIC_CXR_JPG_ROOT / "mimic-cxr-2.0.0-metadata.csv.gz"
SPLIT_FILE = MIMIC_CXR_JPG_ROOT / "mimic-cxr-2.0.0-split.csv.gz"
CHEXPERT_FILE = MIMIC_CXR_JPG_ROOT / "mimic-cxr-2.0.0-chexpert.csv.gz"
RADIOLOGIST_FILE = MIMIC_CXR_JPG_ROOT / "mimic-cxr-2.1.0-test-set-labeled.csv"
TABLE_FILES = [SPLIT_FILE.name, CHEXPERT_FILE.name, RADIOLOGIST_FILE.name]

MODELS_DIR = Path(r"E:\vlm_models")
LLAMA_SERVER = MODELS_DIR / "llama.cpp" / "llama-server.exe"      # build b11887
JAVA_HOME = next((MODELS_DIR / "jre").glob("jdk-*"), MODELS_DIR / "jre") if (MODELS_DIR / "jre").exists() else None
MEDGEMMA_GGUF = MODELS_DIR / "medgemma" / "medgemma-4b-it-Q4_K_M.gguf"
MEDGEMMA_GGUF_Q8 = MODELS_DIR / "medgemma" / "medgemma-4b-it-Q8_0.gguf"
MEDGEMMA_MMPROJ = MODELS_DIR / "medgemma" / "mmproj-F16.gguf"
CHEXBERT_WEIGHTS = MODELS_DIR / "scorers" / "chexbert.pth"
METEOR_DIR = MODELS_DIR / "meteor"                                 # jar + data copied here (no spaces in path)
R2GEN_DIR = MODELS_DIR / "r2gen"                                   # src/ (code) + model_mimic_cxr.pth
R2GEN_CHECKPOINT_GDRIVE = "1sbBOnvJMDarHhbg8WppyZPZvan5JnoyC"     # from R2Gen data/r2gen.md
# M2 since protocol v1.2 (R2Gen vocabulary could not be matched): Hugging Face model, cached in HF_HOME
SWINBERT_REPO = "IAMJB/chexpert-mimic-cxr-findings-baseline"
SWINBERT_REVISION = "5bed2b551d7cadfe08f0757d29cc054dc1adb60d"

# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
PHYSIONET_BASE = "https://physionet.org/files"
CXR_JPG_PROJECT = "mimic-cxr-jpg/2.1.0"
TEST_STORE_SIZE = 1024          # shorter side of stored test images (px)
FETCH_WORKERS = 8
FETCH_RETRIES = 4

# ---------------------------------------------------------------------------
# Evaluation set (PROTOCOL section 2)
# ---------------------------------------------------------------------------
FRONTAL_VIEWS = ["PA", "AP"]    # order = preference
SEED = 42

# ---------------------------------------------------------------------------
# Models (PROTOCOL section 3)
# ---------------------------------------------------------------------------
VOCAB_THRESHOLD = 10            # R2Gen, MIMIC-CXR
MAX_TOKENS = 100                # M1 (R2Gen max_seq_length)
BEAM_SIZE = 3                   # M1
SWINBERT_BEAMS = 2              # M2, as in the model's generation_config ("beam_width": 2)
SWINBERT_MAX_LENGTH = 128       # M2, word pieces incl. start token

CNN_RNN = dict(embed_dim=256, hidden_dim=512, attn_dim=256, dropout=0.5, lr=4e-4, batch_size=64,
               max_epochs=30, patience=3, val_fraction=0.05, seeds=[42, 43, 44])
CXR_ENCODER = "densenet121-res224-chex"   # torchxrayvision, CheXpert only (never saw MIMIC)

MEDGEMMA_SYSTEM = "You are an expert radiologist."
MEDGEMMA_PROMPT = ("Describe the findings of this chest X-ray. Write only the FINDINGS section of a "
                   "radiology report, in the style of a MIMIC-CXR report, as one paragraph. "
                   "Do not write an impression.")
MEDGEMMA_MAX_TOKENS = 300
MEDGEMMA_PORT = 8091
MEDGEMMA_THREADS = 4            # physical cores of the i7-1165G7
QUANT_SENSITIVITY_N = 200
# v1.3 sensitivity prompts (200 Q8 studies, Q4 weights); MEDGEMMA_PROMPT stays primary
MEDGEMMA_ALT_PROMPTS = {
    "p1": "Describe the findings of this chest X-ray.",
    "p2": ("Describe the findings of this chest X-ray, covering in turn the lungs, the pleura, the heart and "
           "mediastinum, the bones, and any lines or devices. Write only the FINDINGS section of a radiology "
           "report, as one paragraph. Do not write an impression."),
}
MEDGEMMA_SHORT_TOKENS = 100     # v1.3 length sensitivity

MODEL_NAMES = {"cnn_rnn": "CNN-RNN", "swinbert": "Swin-BERT", "medgemma": "MedGemma-4B",
               "template": "Normal template", "random": "Random retrieval"}
MAIN_MODELS = ["cnn_rnn", "swinbert", "medgemma"]
BASELINES = ["template", "random"]

# ---------------------------------------------------------------------------
# Clinical efficacy (PROTOCOL section 4)
# ---------------------------------------------------------------------------
CHEXPERT_LABELS = [
    "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema",
    "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
    "Pleural Other", "Fracture", "Support Devices", "No Finding",
]                                # CheXbert output order
FINDING_LABELS = [l for l in CHEXPERT_LABELS if l != "No Finding"]      # 13, hallucination set
FIVE_LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
# CheXbert classes per head: 0 blank, 1 positive, 2 negative, 3 uncertain ("No Finding": 0 blank, 1 positive)
POS, NEG, UNC, BLANK = 1, 0, -1, None   # values in our label tables (CheXpert file convention)

# ---------------------------------------------------------------------------
# Statistics (PROTOCOL section 5)
# ---------------------------------------------------------------------------
N_BOOT = 1000
ALPHA = 0.05
# v1.3 wording rules
SIMILAR_MARGIN = {"CE_f1": 0.03, "hallucination_rate": 0.05}
BASELINE_COMPARABLE = 0.10      # relative to the model's value, descriptive
RHO_BANDS = [(0.50, "strongly"), (0.30, "moderately"), (0.10, "weakly"), (0.0, "not")]
SMALL_CELL = 10                 # counts below this are shown as "<10" in shared files
