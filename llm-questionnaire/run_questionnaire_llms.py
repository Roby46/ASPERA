
import json
import random
from pathlib import Path
import pandas as pd
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from ASTRA.evaluation_functions_v2 import eval_q1_presence, eval_q2_cardinality, eval_q3_localization, eval_q4_dimension
from utils.llm import *

# CONFIG
INPUT_FILE = "ASPERA/ASPERA-500.json"
CONFIG_FILE = "ASPERA/metadata.json"
MODEL = "gemini"  # mistral | claude | gemini | grok | llama --- mistral_thinking | claude_thinking --- mistral4 | claude 5
TS_REPRESENTATION = "image"  # raw | image | llm_text | chatts_text
EXTRA = "ts_only"  # ts_only | features | spectral_image | pamap_image
assert TS_REPRESENTATION in ("image", "llm_text", "chatts_text") and EXTRA in ("ts_only", "features", "spectral_image", "pamap_image")
THINKING = MODEL.endswith("_thinking")  # adds thinking-token columns/files only for thinking models

DATA_DIR = Path("Data/anomaly_detection")
TSBU_DIR = DATA_DIR / "TSB-AD-U"
SHAD_DIR = DATA_DIR / "SHAD"

CHATTS_DIR = Path("llm-questionnaire/chatts_descriptions")
DESC_REPRESENTATIONS = ("llm_text", "chatts_text")

def load_chatts(questionnaire_id, representation, task):
    with open(CHATTS_DIR / str(questionnaire_id) / representation / f"{task}.json", "r", encoding="utf-8") as f:
        return json.load(f)

# Outputs are saved next to this script, whatever the working directory is
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
RESULTS_DIR = OUTPUT_DIR / "results"
DESC_COST_DIR = OUTPUT_DIR / "description_costs"
RUN_NAME = f"{MODEL}_{TS_REPRESENTATION}_{EXTRA}"
RENDERED_DIR = OUTPUT_DIR / "rendered" / RUN_NAME  # one folder per run, so runs never overwrite each other
for folder in (RESULTS_DIR, DESC_COST_DIR, RENDERED_DIR): folder.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)

TASKS = ["ad_detect_presence", "ad_detect_cardinality", "ad_detect_localization", "ad_explain_dimension"]

# Columns and rows are always built from the same lists, so they cannot get misaligned.
def task_cols(t):
    cols = [f"{t}_response", f"{t}_score_raw", f"{t}_score_adjusted", f"{t}_time", f"{t}_prompt_tokens", f"{t}_completion_tokens", f"{t}_total_tokens"]
    return cols + [f"{t}_thinking_tokens"] if THINKING else cols

def desc_cols(t):
    cols = []
    for kind in ("primary", "extra"):
        cols += [f"{t}_description_{kind}_prompt_tokens", f"{t}_description_{kind}_completion_tokens", f"{t}_description_{kind}_total_tokens"]
        if THINKING: cols.append(f"{t}_description_{kind}_thinking_tokens")
    return cols

def last_thinking(llm):
    """Thinking tokens (estimate) of the last call; 0 for models without thinking."""
    return getattr(llm, "last_thinking_tokens", 0)

# =====================================================
# LOAD QUESTIONNAIRE + CONFIGS
# =====================================================

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

with open(CONFIG_FILE, "r", encoding="utf-8") as f:
    configs = json.load(f)

# =====================================================
# SAMPLE QUESTIONNAIRES
# =====================================================
selected_qs = data
print(f"Selected {len(selected_qs)} questionnaires")

# =====================================================
# DATA LOADING
# =====================================================

def load_series(dataset):
    shad_path = SHAD_DIR.rglob(f"{dataset}.csv")
    shad_path = next(shad_path, None)

    if shad_path is not None:
        df = pd.read_csv(shad_path)
        return df, "SHAD"

    tsb_path = TSBU_DIR / f"{dataset}.csv"
    if tsb_path.exists():
        df = pd.read_csv(tsb_path)
        return df, "TSB-U"

    raise FileNotFoundError(dataset)

def show_raw(series, task):
    print(f"\nRAW SERIES [{task}] (first 20 values):")
    print(series[:20])

def round_nested(obj, decimals=2):
    if isinstance(obj, float):
        return round(obj, decimals)

    elif isinstance(obj, list):
        return [round_nested(x, decimals) for x in obj]

    elif isinstance(obj, dict):
        return {k: round_nested(v, decimals) for k, v in obj.items()}

    else:
        return obj

# =====================================================
# OUTPUT FILES (the condition is fixed for the whole run)
# =====================================================

ts_representation, extra = TS_REPRESENTATION, EXTRA
filename = RESULTS_DIR / f"results_{RUN_NAME}.csv"
desc_filename = DESC_COST_DIR / f"description_costs_{RUN_NAME}.csv"

columns = ["questionnaire_id"] + [c for t in TASKS for c in task_cols(t)] + ["questionnaire_total_tokens"]
desc_columns = ["questionnaire_id"] + [c for t in TASKS for c in desc_cols(t)]

if not filename.exists(): pd.DataFrame(columns=columns).to_csv(filename, index=False)
if ts_representation in DESC_REPRESENTATIONS and not desc_filename.exists(): pd.DataFrame(columns=desc_columns).to_csv(desc_filename, index=False)

completed = set(pd.read_csv(filename)["questionnaire_id"].astype(int))

# =====================================================
# RUN QUESTIONNAIRES LOOP
# =====================================================

for q in selected_qs:

    print("QUESTIONNAIRE:", q["questionnaire_id"])
    print("CONDITION:", ts_representation, extra)
    print("--------------------------------------------")

    if q["questionnaire_id"] in completed:
        print(f"Skipping questionnaire {q['questionnaire_id']} (already completed)")
        continue

    q_dir = RENDERED_DIR / str(q["questionnaire_id"])
    q_dir.mkdir(parents=True, exist_ok=True)

    q_row = {c: None for c in columns}
    q_row["questionnaire_id"] = q["questionnaire_id"]
    q_row["questionnaire_total_tokens"] = 0

    q_row_desc = {c: 0 for c in desc_columns}
    q_row_desc["questionnaire_id"] = q["questionnaire_id"]

    questionnaire_total_tokens = 0  
    for item in q["items"]:

        print("\n" + "=" * 80)
        print("TASK:", item["task"])
        print("DATASET:", item["dataset"])

        df, dtype = load_series(item["dataset"])
        cfg = configs[str(item["config_id"])]

        if dtype == "SHAD":
            visible_dims = cfg["labels"]["sampled_dimensions"]
            vis_map = {i: d for i, d in enumerate(visible_dims)}
            rev_map = {d: i for i, d in enumerate(visible_dims)}
        
        print_config_info(cfg)

        start = cfg["window_start"]
        end = cfg["window_end"]
        window_df = df.iloc[start:end + 1]

        extra_path = ""
        raw_img_path = q_dir / f"{item['task']}_raw.png"

        if dtype == "TSB-U":
            series = window_df["Data"].values
            selected_dims = None
            plot_ts_single(series, raw_img_path)

        else:
            selected_dims = cfg["labels"]["sampled_dimensions"]
            series = window_df[selected_dims].values
            plot_shad_multivariate(window_df[selected_dims], raw_img_path)

        print("Saved raw image:", raw_img_path)

        prompt = build_prompt_header(
            task=item["task"],
            ts_representation=ts_representation,
            extra_modality=extra,
            dtype=dtype
        )

        llm = build_model(MODEL)

        print("Model:", llm.model)

        desc_primary_prompt_tokens = 0
        desc_primary_completion_tokens = 0
        desc_primary_total_tokens = 0
        desc_primary_thinking_tokens = 0
        desc_extra_prompt_tokens = 0
        desc_extra_completion_tokens = 0
        desc_extra_total_tokens = 0
        desc_extra_thinking_tokens = 0

        n_images = 0
        if extra == "ts_only":
            if ts_representation == "image":
                print("LLM PROMPT\n", prompt)
                n_images = 1
            elif ts_representation == "raw":
                prompt += "\n\nPRIMARY REPRESENTATION\n"
                if dtype == "TSB-U":
                    values = [
                        round(float(x), 2)
                        for x in window_df["Data"].values
                    ]
                    prompt += str(values)
                else:  
                    for i, dim in enumerate(selected_dims):
                        values = [
                            round(float(x), 2)
                            for x in window_df[dim].values
                        ]
                        prompt += f"\nDimension {i}:\n"
                        prompt += str(values)
                        prompt += "\n"
                print("LLM PROMPT\n")
            elif ts_representation == "llm_text":
                description_prompt=build_ts_description_prompt(dtype)
                description, _, desc_primary_prompt_tokens, desc_primary_completion_tokens, desc_primary_total_tokens = llm.image(description_prompt, str(raw_img_path))
                desc_primary_thinking_tokens = last_thinking(llm)
                prompt += "\n\nPRIMARY REPRESENTATION\n"
                prompt += description
            elif ts_representation == "chatts_text":
                rec = load_chatts(q["questionnaire_id"], "ts_only", item["task"])
                desc_primary_prompt_tokens, desc_primary_completion_tokens, desc_primary_total_tokens = rec["prompt_tokens"], rec["completion_tokens"], rec["total_tokens"]
                prompt += f"\n\n{rec['title']}\n" + rec["description"]

        if extra != "ts_only":
            if ts_representation == "image":
                extra_path = q_dir / f"{item['task']}_{extra}.png"
                render_extra_modality(extra,series,dtype,extra_path,dim_names=selected_dims)
                n_images = 2
            elif ts_representation == "llm_text":
                description_prompt=build_ts_description_prompt(dtype)
                description, _, desc_primary_prompt_tokens, desc_primary_completion_tokens, desc_primary_total_tokens = llm.image(description_prompt, str(raw_img_path))
                desc_primary_thinking_tokens = last_thinking(llm)
                prompt += "\n\nPRIMARY REPRESENTATION\n"
                prompt += description
                extra_path = q_dir / f"{item['task']}_{extra}.png"
                render_extra_modality(extra,series,dtype,extra_path,dim_names=selected_dims)
                description_prompt = build_ts_extra_description_prompt(dtype, extra)
                description, _, desc_extra_prompt_tokens, desc_extra_completion_tokens, desc_extra_total_tokens = llm.image(description_prompt, str(extra_path))
                desc_extra_thinking_tokens = last_thinking(llm)
                prompt += "\nEXTRA REPRESENTATION\n"
                prompt += description
                n_images=0
            elif ts_representation == "chatts_text":
                rec = load_chatts(q["questionnaire_id"], "ts_only", item["task"])
                desc_primary_prompt_tokens, desc_primary_completion_tokens, desc_primary_total_tokens = rec["prompt_tokens"], rec["completion_tokens"], rec["total_tokens"]
                prompt += f"\n\n{rec['title']}\n" + rec["description"]
                rec = load_chatts(q["questionnaire_id"], extra, item["task"])
                desc_extra_prompt_tokens, desc_extra_completion_tokens, desc_extra_total_tokens = rec["prompt_tokens"], rec["completion_tokens"], rec["total_tokens"]
                prompt += f"\n\n{rec['title']}\n" + rec["description"]
            elif ts_representation == "raw":
                prompt += "\n\nPRIMARY REPRESENTATION\n"
                if dtype == "TSB-U":
                    values = [
                        round(float(x), 2)
                        for x in window_df["Data"].values
                    ]
                    prompt += str(values)
                else:  
                    for i, dim in enumerate(selected_dims):
                        values = [
                            round(float(x), 2)
                            for x in window_df[dim].values
                        ]
                        prompt += f"\nDimension {i}:\n"
                        prompt += str(values)
                        prompt += "\n"      
                raw_extra=""
                if(extra == "features"):    
                    if dtype == "TSB-U":
                        raw_extra = compute_feature_map(series, nperseg=512)
                        raw_extra = format_feature_map_for_llm(raw_extra)
                    else:
                        raw_extra = compute_feature_map_multidim(series, dim_names=selected_dims, nperseg=256)
                        raw_extra = format_feature_map_multidim_for_llm(raw_extra)
                elif(extra == "spectral_image"):
                    if dtype == "TSB-U":
                        raw_extra = compute_spectrogram(series, nperseg=256)
                        raw_extra = format_spectrogram_for_llm(raw_extra)
                    else:
                        raw_extra = compute_spectrogram_multidim(series, dim_names=selected_dims, nperseg=256)
                        raw_extra = format_spectrogram_multidim_for_llm(raw_extra)
                elif(extra == "pamap_image"):
                    if dtype == "TSB-U":
                        raw_extra = compute_matrix_profile(series, temporal_stride=128)
                        raw_extra = format_matrix_profile_for_llm(raw_extra,dim_name="Data",temporal_stride=128)
                    else:
                        raw_extra = compute_matrix_profile_multidim(series, dim_names=selected_dims, temporal_stride=128)
                        raw_extra = format_matrix_profile_multidim_for_llm(raw_extra, temporal_stride=128)
                prompt += "\nEXTRA REPRESENTATION\n"
                prompt += json.dumps(round_nested(raw_extra, 2))
       
        print("----\n This is the prompt \n",  prompt, "\n-----")
    
        if(n_images == 0) : 
            response, elapsed,prompt_tokens,completion_tokens,total_tokens = llm.text(prompt)
        elif (n_images == 1):
           response, elapsed,prompt_tokens,completion_tokens,total_tokens = llm.image(prompt, str(raw_img_path))
        elif (n_images == 2):
            response, elapsed,prompt_tokens,completion_tokens,total_tokens = llm.images(prompt, str(raw_img_path), str(extra_path))

        thinking_tokens = last_thinking(llm)
        thinking_text = getattr(llm, "last_thinking_text", "")

        print("\nLLM RESPONSE:")
        print(response)

        task = item["task"]

        
        raw_response_path = q_dir / f"{task}_raw_response.txt"
        with open(raw_response_path, "w", encoding="utf-8") as f:
            f.write(response)

        if THINKING:
            thinking_path = q_dir / f"{task}_thinking.txt"
            with open(thinking_path, "w", encoding="utf-8") as f:
                f.write(thinking_text)
            print("THINKING TOKENS (est.):", thinking_tokens)

        if task == "ad_detect_presence":
            prediction=parse_yes_no(response)
            result = eval_q1_presence(window_df, prediction)
        elif task == "ad_detect_cardinality":
            prediction=parse_int(response)
            result = eval_q2_cardinality(window_df, prediction)
        elif task == "ad_detect_localization":
            prediction=parse_int(response)
            result = eval_q3_localization(window_df, prediction)
        elif task == "ad_explain_dimension":
            prediction=parse_list(response)
            result = eval_q4_dimension(window_df, cfg, prediction)
        else:
            result = None

        if result is not None:
            score = result["raw_score"]
            adj_score = result["adjusted_score"]
            parsed_response = result["parsed"]
        else:
            score = None
            adj_score = None
            parsed_response = None 

        print ("PARSED RESPONSE: ", parsed_response)
        print("EVAL SCORE:", score, adj_score)

        q_row[f"{task}_response"] = parsed_response
        q_row[f"{task}_score_raw"] = score
        q_row[f"{task}_score_adjusted"] = adj_score
        q_row[f"{task}_time"] = elapsed
        q_row[f"{task}_prompt_tokens"] = prompt_tokens
        q_row[f"{task}_completion_tokens"] = completion_tokens
        q_row[f"{task}_total_tokens"] = total_tokens
        if THINKING: q_row[f"{task}_thinking_tokens"] = thinking_tokens

        if ts_representation in DESC_REPRESENTATIONS:
            q_row_desc[f"{task}_description_primary_prompt_tokens"] = desc_primary_prompt_tokens
            q_row_desc[f"{task}_description_primary_completion_tokens"] = desc_primary_completion_tokens
            q_row_desc[f"{task}_description_primary_total_tokens"] = desc_primary_total_tokens
            q_row_desc[f"{task}_description_extra_prompt_tokens"] = desc_extra_prompt_tokens
            q_row_desc[f"{task}_description_extra_completion_tokens"] = desc_extra_completion_tokens
            q_row_desc[f"{task}_description_extra_total_tokens"] = desc_extra_total_tokens
            if THINKING:
                q_row_desc[f"{task}_description_primary_thinking_tokens"] = desc_primary_thinking_tokens
                q_row_desc[f"{task}_description_extra_thinking_tokens"] = desc_extra_thinking_tokens

        questionnaire_total_tokens += total_tokens
    
    q_row["questionnaire_total_tokens"] = questionnaire_total_tokens
    pd.DataFrame([q_row], columns=columns).to_csv(filename, mode="a", header=False, index=False)

    if ts_representation in DESC_REPRESENTATIONS:
        pd.DataFrame([q_row_desc], columns=desc_columns).to_csv(desc_filename, mode="a", header=False, index=False)