import os
import json
import csv
import nltk
from collections import defaultdict

# Import the necessary ROUGE-L calculator
# NOTE: This requires 'pip install rouge-score'
from rouge_score import rouge_scorer

from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize


TEST_LABEL_PATH = "data/testing_data/testing_label.json"

PRED_FILES = [
    "data/testing_data/test_greedy.txt",
    "data/testing_data/test_beam.txt",
]


def load_test_labels(path):
    """Loads and preprocesses test labels into a dictionary mapping video ID to a list of captions."""
    if not os.path.exists(path):
        print(f"[EVAL] ERROR: Cannot find test labels at {path}")
        print("Create data/testing_data/testing_label.json in the same format as training_label.json.")
        return None

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    label_map = {}

    if isinstance(data, list):
        for item in data:
            vid = item.get("id")
            caps = item.get("caption")
            if vid and caps:
                label_map[vid] = caps
                if vid.endswith(".avi"):
                    label_map[vid[:-4]] = caps
    elif isinstance(data, dict):
        for vid, caps in data.items():
            label_map[vid] = caps
            if vid.endswith(".avi"):
                label_map[vid[:-4]] = caps
    
    print(f"[EVAL] Loaded {len(label_map)} labeled video IDs.")
    return label_map


def load_predictions(pred_file):
    """
    Loads predictions from CSV format: video_id,caption,score
    Returns: list of (video_id, caption) tuples
    """
    if not os.path.exists(pred_file):
        print(f"[EVAL] WARNING: Prediction file {pred_file} not found. Skipping.")
        return []

    preds_list = []
    with open(pred_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                vid = row[0].strip()
                caption = row[1].strip()
                preds_list.append((vid, caption))

    print(f"[EVAL] Loaded {len(preds_list)} predictions from {pred_file}")
    return preds_list


def prepare_data_for_eval(preds_list, label_map):
    """
    Filters predictions and prepares data for evaluation.
    - hyps (list of strings): Predicted captions
    - refs (list of list of strings): Reference captions [[r1, r2, ...], ...]
    - references_tokens, hyps_tokens: for NLTK BLEU
    """
    hyps = [] # Predicted captions (string)
    refs = [] # List of reference captions (list of strings)
    references_tokens = []
    hyps_tokens = []
    used_ids = []

    for vid, pred in preds_list:
        vid_no_ext = vid.replace(".avi", "")
        
        # Determine the key to use for lookup
        key = vid if vid in label_map else vid_no_ext
        
        if key not in label_map:
            continue

        caps = label_map[key]
        if isinstance(caps, str):
            caps = [caps]
        
        # 1. Prepare for ROUGE-L
        hyps.append(pred.lower())
        refs.append([c.lower() for c in caps])
        
        # 2. Prepare for NLTK BLEU
        tokenized_refs = [word_tokenize(c.lower()) for c in caps]
        references_tokens.append(tokenized_refs)
        
        hyp_tokens = word_tokenize(pred.lower())
        hyps_tokens.append(hyp_tokens)

        used_ids.append(vid)

    if not used_ids:
        print("[EVAL] No overlapping ids. Nothing to evaluate.")
        return None, None, None, None, None

    print(f"[EVAL] Using {len(used_ids)} labeled examples for evaluation.")
    return used_ids, hyps, refs, references_tokens, hyps_tokens


def calculate_rouge_l(hyps, refs):
    """
    Calculates ROUGE-L score using the 'rouge-score' library.
    Note: This is an unverified implementation compared to the COCO official script,
    but it's the easiest to implement.
    """
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    
    total_score = 0
    num_pairs = 0
    
    # ROUGE-L calculation needs to compare one hypothesis against all references.
    for hyp, ref_list in zip(hyps, refs):
        # We calculate the ROUGE-L score for the hypothesis against each reference
        # and take the maximum F-score (ROUGE-L F1) as the score for that sample.
        max_fscore = 0
        for ref in ref_list:
            scores = scorer.score(ref, hyp)
            fscore = scores['rougeL'].fmeasure
            max_fscore = max(max_fscore, fscore)
        
        total_score += max_fscore
        num_pairs += 1

    return (total_score / num_pairs) * 100 if num_pairs > 0 else 0


def evaluate_one_file(pred_file, label_map):
    preds_list = load_predictions(pred_file)
    if not preds_list:
        return

    used_ids, hyps, refs, references_tokens, hyps_tokens = prepare_data_for_eval(preds_list, label_map)
    
    if not used_ids:
        return

    # Dictionary to hold all final scores
    scores = {}

    # ---- BLEU ----
    smooth_fn = SmoothingFunction().method1
    scores['BLEU-1'] = corpus_bleu(references_tokens, hyps_tokens, weights=(1, 0, 0, 0), smoothing_function=smooth_fn) * 100
    scores['BLEU-2'] = corpus_bleu(references_tokens, hyps_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smooth_fn) * 100
    scores['BLEU-3'] = corpus_bleu(references_tokens, hyps_tokens, weights=(1/3, 1/3, 1/3, 0), smoothing_function=smooth_fn) * 100
    scores['BLEU-4'] = corpus_bleu(references_tokens, hyps_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth_fn) * 100

    # ---- ROUGE-L ----
    scores['ROUGE-L'] = calculate_rouge_l(hyps, refs)

    print("\n========== TEST EVALUATION ==========")
    print(f"Predictions file : {pred_file}")
    print(f"BLEU-1  : {scores.get('BLEU-1', 0):.2f}")
    print(f"BLEU-2  : {scores.get('BLEU-2', 0):.2f}")
    print(f"BLEU-3  : {scores.get('BLEU-3', 0):.2f}")
    print(f"BLEU-4  : {scores.get('BLEU-4', 0):.2f}")
    print(f"ROUGE-L : {scores.get('ROUGE-L', 0):.2f}")
    print("=====================================\n")


def main():
    label_map = load_test_labels(TEST_LABEL_PATH)
    if label_map is None:
        return

    for pred_file in PRED_FILES:
        evaluate_one_file(pred_file, label_map)


if __name__ == "__main__":
    main()