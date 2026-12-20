from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

TRAIN_CSV = DATA_RAW_DIR / "train.csv"
TEST_CSV = DATA_RAW_DIR / "test.csv"

# Mirror of Xiang Zhang's original AG News CSV distribution
AG_NEWS_URLS = {
    "train": (
        "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
        TRAIN_CSV,
    ),
    "test": (
        "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv",
        TEST_CSV,
    ),
}

CLASS_NAMES = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech",
}
LABEL_ORDER = [1, 2, 3, 4]
LABEL_NAMES = [CLASS_NAMES[i] for i in LABEL_ORDER]

RANDOM_SEED = 42
CV_SPLITS = 5

TFIDF_PARAMS = {
    "lowercase": True,
    "strip_accents": "unicode",
    "sublinear_tf": True,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 50000,
}

PARAM_GRIDS = {
    "MultinomialNB": {
        "clf__alpha": [0.1, 0.5, 1.0],
    },
    "LogisticRegression": {
        "clf__C": [0.5, 1.0, 2.0, 4.0],
    },
    "LinearSVC": {
        "clf__C": [0.1, 0.25, 0.5, 1.0],
    },
}
