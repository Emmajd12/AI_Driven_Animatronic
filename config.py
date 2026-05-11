from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "saved_models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DATASET_PATH = DATA_DIR / "dataset2.csv"
KEY_PATH = DATA_DIR / "dataset2_key.csv"

TEST_SIZE = 0.10
RANDOM_STATE = 42

# Text vectorization
NGRAM_RANGE = (1, 2)
MAX_FEATURES = 5000

# Response selection
TOP_K_NEIGHBORS = 3
CATEGORY_BONUS = 0.20
REPETITION_PENALTY = 0.15
ENGAGEMENT_BONUS = 0.03
RECENT_RESPONSE_WINDOW = 5

# Saved artifact names
BASELINE_MODEL_PATH = MODEL_DIR / "baseline_response_classifier.joblib"
HYBRID_MODEL_PATH = MODEL_DIR / "hybrid_chatbot_model.joblib"
SPLIT_INFO_PATH = OUTPUT_DIR / "data_split.json"
METRICS_PATH = OUTPUT_DIR / "metrics.json"
QUALITATIVE_REVIEW_PATH = OUTPUT_DIR / "qualitative_review.csv"

# Animatronic cat hardware
# min/max are numeric safety clamps. Keep min lower than max.
# open/closed are the mechanism endpoints used for expression and mouth sync.
# If you change Arduino safety limits, update the .ino sketch and re-upload too.
ANIMATRONICS_ENABLED = True
ANIMATRONICS_MOCK = False
ANIMATRONICS_SERIAL_PORT = "COM3"
ANIMATRONICS_BAUD_RATE = 115200
ANIMATRONICS_SERIAL_TIMEOUT = 0.05
ANIMATRONICS_PRINT_COMMANDS = False

SERVO_CALIBRATION = {
    "eye_h": {"min": 48, "max": 132, "neutral": 90, "invert": False},
    "lid_l": {"min": 21, "max": 129, "neutral": 90, "open": 129, "closed": 21, "invert": False},
    "lid_r": {"min": 24, "max": 144, "neutral": 63, "open": 24, "closed": 144, "invert": False},
    # For this mechanism, 84 is closed and 69 is open.
    "mouth": {"min": 96, "max": 105, "neutral": 105, "open": 96, "closed": 105, "invert": False},
}

# Ignore tiny servo command changes that can sound or look like twitching.
# The left eyelid has a larger travel range, so it benefits from a slightly
# larger deadband than the right eyelid.
SERVO_COMMAND_DEADBAND = {
    "eye_h": 1,
    "lid_l": 3,
    "lid_r": 2,
    "mouth": 0,
}

MOUTH_SYNC = {
    "smoothing_factor": 0.45,
    "attack_factor": 0.85,
    "release_factor": 0.35,
    "update_interval_seconds": 0.02,
    "amplitude_floor": 0.015,
    "amplitude_ceiling": 0.18,
    "deadband_angle": 0.75,
    "max_angle_step": 10.0,
}

# Real TTS mode generates a fresh temporary WAV for each response, analyzes it,
# plays it once, then deletes it. Audio is never reused for future responses.
# Set use_live_audio_monitor=True only if you want the older mic/loopback mode.
LIVE_TTS = {
    "rate": 180,
    "volume": 1.0,
    "voice_index": 0,
    "use_live_audio_monitor": False,
    "audio_device": None,
    "sample_rate": 44100,
    "block_size": 512,
    "speech_start_delay_seconds": 0.0,
    "mouth_start_delay_seconds": 0.0,
    "pre_roll_amplitude": 0.11,
    # Generated WAVs can start at slightly different loudness levels. These
    # settings condition each new response envelope so quiet first syllables
    # still move the mouth on time.
    "normalize_generated_envelope": True,
    "generated_envelope_reference_percentile": 92.0,
    "generated_envelope_target_ceiling": 0.18,
    "max_generated_envelope_gain": 3.0,
    "speech_onset_threshold_ratio": 0.03,
    "speech_onset_min_amplitude": 0.002,
    "mouth_onset_boost_seconds": 0.16,
}
