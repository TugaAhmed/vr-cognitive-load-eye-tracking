from pathlib import Path

TASKS = ["restorer", "formfusion", "colorcraze"]
PARTICIPANTS_NO = 35

# paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"
FILTERED_DATA_PATH = PROJECT_ROOT / "data" / "filtered"
INTERPOLATED_DATA_PATH = PROJECT_ROOT / "data" / "interpolated"
LOWPASS_DATA_PATH = PROJECT_ROOT / "data" / "lowpass"
EXTRACTED_FEATURES = PROJECT_ROOT / "data" / "extracted_features" 


TRIALS_REPORTS_PATH = PROJECT_ROOT / "data" / "reports" / "trials_report"
TRIALS_METADATA_PATH = PROJECT_ROOT / "data" / "reports" / "metadata"

# filtering
FILTERED_PARTICIPANTS = [16 , 33]
SUBJECT_INVALID_THRESHOLD = 0.2
TRIAL_INVALID_THRESHOLD = 0.2

DT_GAP_THRESHOLD = 0.03  # seconds (30 ms)
INVALID_BLOCK_THRESHOLD = 0.03 # 30 ms

GAP_RATIO_THRESHOLD = 0.2
STABILITY_THRESHOLD = 0.5
MIN_TRIAL_DURATION = 1.0


INITIAL_TRIM_SECONDS = 0.5  # remove first 0.5s from first trial
LOWPASS_CUTOFF = 20  # Hz


# blink thresholds
BLINK_MIN_DURATION = 0.05 # 50 ms
BLINK_MAX_DURATION = 0.6 # 600 ms
BLINK_MERGE_GAP =  0.1 #100 ms 

# fixation thresholds
FIXATION_DISPERSION_THRESHOLD = 1.5 #degree 
FIXATION_MIN_DURATION = 0.2  # 200 ms 
FIXATION_FREQUENCY_THRESHOLD = 30 # hz 

# saccades thresholds 
SACCADE_MIN_VELOCITY_THRESHOLD = 50.0  #degree / sec
SACCADE_MAX_VELOCITY_THRESHOLD = 800.0  #degree / sec
SACCADE_MIN_DURATION_THERSHOLD = 0.02 # 20 ms 
SACCADE_MAX_DURATION_THRESHOLD = 0.15 # 150 MS 
SACCADE_MAX_DELTA_T = 0.03 # 30 ms 


# Memory capacity
MEMORY_CAPACITY_LIMT = 4  # used for labeling memory task 
TEST_PARTICIPANTS = [5, 9, 14, 26, 30]


# machine learning 
RANDOM_SEED = 42

DROP_COLS = ["blink_count","total_blink_duration","invalid_blink_count","invalid_blink_ratio","num_long_blinks","total_long_blink_time",
             "num_fixations","total_fixation_duration","num_saccades","total_saccade_duration","total_amplitude","num_object_transitions"] # drop duration dependent features
TRIALS_NO = 300 # for optuna

EXPERIMENTS = {

    "LogisticRegression": [
        "elasticnet",
        "corr_anova", 
        "corr_mi",
    ],

    "GradientBoosting": [
        "corr_mi",
        "corr_anova", 
        "elasticnet",

    ],

    "SVM": [
        "corr_mi",
        "corr_anova", 
        "elasticnet", 
    ],

    "kNN": [
        "corr_mi", 
        "corr_anova",
        "elasticnet",  
    ],

    "RandomForest": [
        "corr_mi",
        "elasticnet", 
        "corr_anova", 
    ],

    "XGB": [
        "corr_mi",
        "elasticnet", 
        "corr_anova",  
    ],

    
}

# Deep learning experiments

RESULTS_PATH = PROJECT_ROOT / "dl_experiments" / "results"
VALIDATION_SIZE = 0.20

BATCH_SIZE = 4
MAX_EPOCHS = 150
PATIENCE = 50
MIN_DELTA = 1e-4

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

CLASSIFICATION_THRESHOLD = 0.5

FEATURES = [
    "gazeOrigin_x", "gazeOrigin_y", "gazeOrigin_z",
    "gazeDirection_x", "gazeDirection_y", "gazeDirection_z",
    "gaze_hit_x", "gaze_hit_y", "gaze_hit_z",
    "isLeftEyeBlinking", "isRightEyeBlinking"
]

# ============================================================
# MODEL ARCHITECTURES
# ============================================================

MODEL_CONFIGS = {
    
    "gru": {
        "input_size": len(FEATURES),
        "hidden_size": 64,
        "num_layers": 1,
        "dropout": 0.2,
    },

    "cnn_lstm": {
        "input_size": len(FEATURES),
        "cnn_channels": 32,
        "hidden_size": 64,
        "num_layers": 1,
        "kernel_size": 3,
        "dropout": 0.2,
    },


    "inception_time": {
        "input_size": len(FEATURES),
        "num_filters": 32,
        "depth": 3,
        "kernel_sizes": [9, 19, 39],
        "bottleneck_channels": 16,
        "dropout": 0.2,
    },

    "transformer": {
        "input_size": len(FEATURES),
        "d_model": 64,
        "nhead": 4,
        "num_layers": 2,
        "dim_feedforward": 128,
        "dropout": 0.2,
        "max_len": 20000,
    },

}




