import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import traceback

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_DIR))  

from ASTRA.evaluation_functions_v2 import eval_q1_presence, eval_q2_cardinality, eval_q3_localization, eval_q4_dimension
from utils.detectors.TSB_AD.model_wrapper import run_Unsupervise_AD, run_Semisupervise_AD
from utils.detectors.score_transformer import response_presence, response_cardinality, response_localization
from utils.detectors.lime import *
from utils.detectors.debug_plots import plot_presence_check, plot_cardinality_check, plot_localization_check, plot_dimension_check


# =====================================================
# CONFIG
# =====================================================
# MODEL_POOL = ["COPOD", "EIF", "HBOS", "IForest", "KMeansAD_U", "KNN", "LOF", "PCA", "RobustPCA", "StreamVAE", "CNN", "USAD", "TSPulse_FT", "LSTMAD", "OmniAnomaly"]
MODEL_POOL = ["KNN"]

# Semi-supervised models are trained on the first TRAIN_RATIO of the series and then score the whole series
SEMISUPERVISE_MODELS = {"StreamVAE", "CNN", "USAD", "TSPulse_FT", "LSTMAD", "OmniAnomaly", "CHARM", "xLSTMAD", "AutoEncoder", "AnomalyTransformer", "TimesNet", "TranAD"}
TRAIN_RATIO = 0.2

# Names expected by the underlying library
MODEL_NAME_ALIASES = {"KMeansAD_U": "KMeansAD"}

INPUT_FILE = REPO_DIR / "ASPERA" / "ASPERA-500.json"
CONFIG_FILE = REPO_DIR / "ASPERA" / "metadata.json"

DATA_DIR = REPO_DIR / "Data" / "anomaly_detection"
TSBU_DIR = DATA_DIR / "TSB-AD-U"
SHAD_DIR = DATA_DIR / "SHAD"

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
RESULTS_DIR = OUTPUT_DIR / "results"
SCORES_DIR = OUTPUT_DIR / "anomaly_scores"
for folder in (RESULTS_DIR, SCORES_DIR): folder.mkdir(parents=True, exist_ok=True)

TASKS = ["ad_detect_presence", "ad_detect_cardinality", "ad_detect_localization", "ad_explain_dimension"]
COLUMNS = ["questionnaire_id"] + [f"{t}_{field}" for t in TASKS for field in ("response", "score_raw", "score_adjusted", "time")]

# =====================================================
# HELPERS
# =====================================================

def save_scores(model_name, questionnaire_id, task, scores):
    out_dir = SCORES_DIR / model_name
    out_dir.mkdir(exist_ok=True)
    np.save(out_dir / f"{questionnaire_id}_{task}.npy", np.asarray(scores))

def run_AD(model_name, X, train_ratio=TRAIN_RATIO):
    resolved_name = MODEL_NAME_ALIASES.get(model_name, model_name)
    if model_name in SEMISUPERVISE_MODELS: return run_Semisupervise_AD(resolved_name, X[:int(len(X) * train_ratio)], X)
    return run_Unsupervise_AD(resolved_name, X)

def load_series(dataset):
    shad_path = next(SHAD_DIR.rglob(f"{dataset}.csv"), None)
    if shad_path is not None: return pd.read_csv(shad_path), "SHAD"
    tsb_path = TSBU_DIR / f"{dataset}.csv"
    if tsb_path.exists(): return pd.read_csv(tsb_path), "TSB-U"
    raise FileNotFoundError(dataset)

def check_result(result, response):
    if result is None: raise ValueError(f"The evaluation could not parse the response: {response!r}")
    return result

# =====================================================
# TASKS
# =====================================================

def solve_univariate(model_name, qid, item, window_df):
    task, dataset_name = item["task"], item["dataset"]
    X = window_df.iloc[:, 0:-1].values.astype(float)
    scores = np.asarray(run_AD(model_name, X))
    save_scores(model_name, qid, task, scores)

    if task == "ad_detect_presence":
        response, threshold = response_presence(scores)
        result = eval_q1_presence(window_df, response)
        plot_presence_check(model_name, qid, dataset_name, window_df, scores, threshold)
    elif task == "ad_detect_cardinality":
        response, threshold = response_cardinality(scores)
        result = eval_q2_cardinality(window_df, int(response))
        plot_cardinality_check(model_name, qid, dataset_name, window_df, scores, threshold)
    elif task == "ad_detect_localization":
        response = response_localization(scores)
        result = eval_q3_localization(window_df, response)
        plot_localization_check(model_name, qid, dataset_name, window_df, scores)
    else:
        raise ValueError(f"Unexpected task for a univariate series: {task}")

    return response, check_result(result, response)

def solve_dimension(model_name, qid, item, cfg, df, window_df):
    task, dataset_name = item["task"], item["dataset"]
    selected_dims = cfg["labels"]["sampled_dimensions"]
    k = len({d for d in selected_dims if f"label_{d}" in df.columns and df[f"label_{d}"].sum() > 0})

    X_full = window_df[selected_dims].ffill().bfill().values.astype(float)
    scores = run_AD(model_name, X_full)
    save_scores(model_name, qid, task, scores)
    target_t = int(np.argmax(np.asarray(scores).reshape(-1)))

    def predict_fn(perturbed_X):
        predictions = []
        for perturbed_instance in np.asarray(perturbed_X):
            X_perturbed = X_full.copy()
            X_perturbed[target_t] = perturbed_instance  # only the explained timestamp is perturbed
            predictions.append(np.asarray(run_AD(model_name, X_perturbed)).reshape(-1)[target_t])
        return np.asarray(predictions)

    explainer = create_lime_explainer(X_full, feature_names=selected_dims)
    weights = explain_instance_lime(explainer, X_full[target_t], predict_fn, len(selected_dims))
    dimension_scores = aggregate_lime_weights(np.asarray([weights]))
    plot_dimension_check(model_name, qid, dataset_name, X_full, selected_dims, dimension_scores, target_t)

    response = np.argsort(dimension_scores)[::-1][:k].tolist()
    return response, check_result(eval_q4_dimension(window_df, cfg, response), response)

# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":

    with open(INPUT_FILE, "r", encoding="utf-8") as f: questionnaires = json.load(f)
    with open(CONFIG_FILE, "r", encoding="utf-8") as f: configs = json.load(f)
    print(f"Found {len(questionnaires)} questionnaires")

    for model_name in MODEL_POOL:

        print(f"\nMODEL: {model_name}\n" + "-" * 44)
        filename = RESULTS_DIR / f"results_sota_{model_name}.csv"
        if not filename.exists(): pd.DataFrame(columns=COLUMNS).to_csv(filename, index=False)
        completed = set(pd.read_csv(filename)["questionnaire_id"].astype(int))

        for q in questionnaires:

            qid = q["questionnaire_id"]
            if qid in completed:
                print(f"Skipping questionnaire {qid} (already completed)")
                continue

            q_row = {c: None for c in COLUMNS}
            q_row["questionnaire_id"] = qid

            try:
                for item in q["items"]:

                    task = item["task"]
                    print("\n" + "=" * 80)
                    print(f"QUESTIONNAIRE: {qid} | MODEL: {model_name} | TASK: {task} | DATASET: {item['dataset']}")

                    df, dtype = load_series(item["dataset"])
                    cfg = configs[str(item["config_id"])]
                    window_df = df.iloc[cfg["window_start"]:cfg["window_end"] + 1]
                    start_time = time.perf_counter()

                    if dtype != "SHAD": response, result = solve_univariate(model_name, qid, item, window_df)
                    elif task == "ad_explain_dimension": response, result = solve_dimension(model_name, qid, item, cfg, df, window_df)
                    else: raise ValueError(f"Unexpected task for a SHAD series: {task}")

                    print("EVAL SCORE:", result["raw_score"], result["adjusted_score"])
                    q_row[f"{task}_response"] = response
                    q_row[f"{task}_score_raw"] = result["raw_score"]
                    q_row[f"{task}_score_adjusted"] = result["adjusted_score"]
                    q_row[f"{task}_time"] = time.perf_counter() - start_time

            except Exception as e:
                print(f"ERROR in questionnaire {qid}, skipping it: {e}")
                traceback.print_exc()
                continue

            pd.DataFrame([q_row], columns=COLUMNS).to_csv(filename, mode="a", header=False, index=False)