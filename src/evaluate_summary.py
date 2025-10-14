import json
import os
import re
import matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report

# -----------------------
# 🔹 Utility Functions
# -----------------------

def clean_text(text):
    return re.sub(r"\s+", " ", text.lower().strip())

def extract_event_type(text):
    """ดึงชื่อ event type เช่น [Attack]"""
    match = re.search(r"\[(.*?)\]", text)
    return match.group(1).strip().lower() if match else "unk"

def extract_arguments(text):
    """ดึง arguments เช่น 'John : Agent building : Target'"""
    text = clean_text(text)
    pairs = re.findall(r"([a-zA-Z0-9_\- ]+)\s*:\s*([a-zA-Z0-9_\- ]+)", text)
    arg_dict = {}
    for arg_text, role in pairs:
        arg_dict[role.strip()] = arg_text.strip()
    return arg_dict

# -----------------------
# 🔹 Evaluation Functions
# -----------------------

def evaluate_event_types(result_file):
    """วัดผล event type ทั้งหมด"""
    gold_labels, pred_labels = [], []
    if not os.path.exists(result_file):
        raise FileNotFoundError(f"❌ ไม่พบไฟล์: {result_file}")

    with open(result_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            gold_event = extract_event_type(data.get("target", ""))
            pred_event = extract_event_type(data.get("prediction", ""))
            gold_labels.append(gold_event)
            pred_labels.append(pred_event)

    report = classification_report(gold_labels, pred_labels, zero_division=0, output_dict=True)
    macro = report["macro avg"]

    return {
        "precision": macro["precision"],
        "recall": macro["recall"],
        "f1": macro["f1-score"],
        "report": report
    }

def evaluate_arguments(result_file):
    """วัดผล argument-level สำหรับ events ที่ตรงกัน"""
    total_p, total_r, total_f1, count = 0, 0, 0, 0
    f1_by_event = defaultdict(list)

    with open(result_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            gold = data.get("target", "")
            pred = data.get("prediction", "")

            gold_event = extract_event_type(gold)
            pred_event = extract_event_type(pred)

            if gold_event == pred_event and gold_event != "unk":
                gold_args = extract_arguments(gold)
                pred_args = extract_arguments(pred)
                gold_set = set(gold_args.items())
                pred_set = set(pred_args.items())

                tp = len(gold_set & pred_set)
                fp = len(pred_set - gold_set)
                fn = len(gold_set - pred_set)

                p = tp / (tp + fp + 1e-9)
                r = tp / (tp + fn + 1e-9)
                f1 = 2 * p * r / (p + r + 1e-9)
                total_p += p
                total_r += r
                total_f1 += f1
                count += 1
                f1_by_event[gold_event].append(f1)

    if count == 0:
        return {"precision": 0, "recall": 0, "f1": 0, "f1_by_event": {}}

    avg_p = total_p / count
    avg_r = total_r / count
    avg_f1 = total_f1 / count
    avg_f1_by_event = {k: sum(v)/len(v) for k, v in f1_by_event.items()}

    return {
        "precision": avg_p,
        "recall": avg_r,
        "f1": avg_f1,
        "f1_by_event": avg_f1_by_event
    }

# -----------------------
# 🔹 Summary + Plot
# -----------------------

def plot_f1_scores(event_f1, arg_f1):
    """แสดงกราฟ F1 ต่อ Event Type"""
    plt.figure(figsize=(10, 6))
    events = sorted(list(set(event_f1.keys()) | set(arg_f1.keys())))
    event_scores = [event_f1.get(e, 0) for e in events]
    arg_scores = [arg_f1.get(e, 0) for e in events]

    plt.barh(events, event_scores, label="Event Type F1", alpha=0.7)
    plt.barh(events, arg_scores, label="Argument F1", alpha=0.7)
    plt.xlabel("F1-score")
    plt.ylabel("Event Type")
    plt.title("F1-score per Event Type (Event vs Argument Level)")
    plt.legend()
    plt.tight_layout()
    plt.show()

def evaluate_all(result_file):
    """รวมการประเมิน Event + Argument"""
    print("📘 Evaluating:", result_file)
    event_results = evaluate_event_types(result_file)
    arg_results = evaluate_arguments(result_file)

    print("\n==============================")
    print("🎯 EVENT TYPE METRICS")
    print("==============================")
    print(f"Precision: {event_results['precision']:.4f}")
    print(f"Recall:    {event_results['recall']:.4f}")
    print(f"F1-score:  {event_results['f1']:.4f}")

    print("\n==============================")
    print("🧩 ARGUMENT METRICS")
    print("==============================")
    print(f"Precision: {arg_results['precision']:.4f}")
    print(f"Recall:    {arg_results['recall']:.4f}")
    print(f"F1-score:  {arg_results['f1']:.4f}")

    # Plot chart of F1 per event
    event_f1_by_type = {k: v["f1-score"] for k, v in event_results["report"].items() if k not in ["micro avg", "macro avg", "weighted avg", "accuracy"]}
    arg_f1_by_type = arg_results["f1_by_event"]

    print("\n📊 Showing F1 comparison chart...")
    plot_f1_scores(event_f1_by_type, arg_f1_by_type)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Summarize Event + Argument evaluation with charts")
    parser.add_argument("--file", type=str, default="outputs/maven_infer_results.jsonl",
                        help="Path to inference results JSONL file")
    args = parser.parse_args()
    evaluate_all(args.file)
