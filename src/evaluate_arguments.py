import json
import os
import re
from collections import Counter

def clean_text(text):
    """ล้างข้อความให้เปรียบเทียบได้ง่ายขึ้น"""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text

def extract_arguments(text):
    """
    ดึง arguments ออกจากรูปแบบ เช่น
    "John : Agent building : Target" → {"Agent": "john", "Target": "building"}
    """
    text = clean_text(text)
    pairs = re.findall(r"([a-zA-Z0-9_\- ]+)\s*:\s*([a-zA-Z0-9_\- ]+)", text)
    arg_dict = {}
    for arg_text, role in pairs:
        arg_dict[role.strip()] = arg_text.strip()
    return arg_dict

def extract_event_type(text):
    """ดึง Event Type เช่น [Attack], [Transport], [Contact]"""
    match = re.search(r"\[(.*?)\]", text)
    return match.group(1).strip().lower() if match else "unk"

def compute_argument_scores(gold_args, pred_args):
    """
    คำนวณ Precision / Recall / F1 ของ arguments (dict-level)
    โดยนับจากการจับคู่ role และค่า arg ที่เหมือนกัน
    """
    gold_set = set(gold_args.items())
    pred_set = set(pred_args.items())

    true_positives = len(gold_set & pred_set)
    false_positives = len(pred_set - gold_set)
    false_negatives = len(gold_set - pred_set)

    precision = true_positives / (true_positives + false_positives + 1e-9)
    recall = true_positives / (true_positives + false_negatives + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)

    return precision, recall, f1

def evaluate_arguments(result_file):
    """วัดผล arguments ทั้งหมดในไฟล์ inference"""
    if not os.path.exists(result_file):
        raise FileNotFoundError(f"❌ ไม่พบไฟล์: {result_file}")

    total_prec, total_rec, total_f1 = 0, 0, 0
    count = 0
    event_counter = Counter()

    with open(result_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            gold = data.get("target", "")
            pred = data.get("prediction", "")

            gold_event = extract_event_type(gold)
            pred_event = extract_event_type(pred)

            # หาก event type ตรงกัน จึงค่อยประเมิน arguments
            if gold_event == pred_event and gold_event != "unk":
                gold_args = extract_arguments(gold)
                pred_args = extract_arguments(pred)
                p, r, f1 = compute_argument_scores(gold_args, pred_args)
                total_prec += p
                total_rec += r
                total_f1 += f1
                count += 1
                event_counter[gold_event] += 1

    if count == 0:
        print("⚠️ ไม่พบ event ที่ตรงกันเพียงพอสำหรับคำนวณ argument metrics.")
        return

    avg_p = total_prec / count
    avg_r = total_rec / count
    avg_f1 = total_f1 / count

    print(f"📊 Evaluated {count} matched events ({len(event_counter)} event types)")
    print(f"\n🎯 Argument Precision: {avg_p:.4f}")
    print(f"🔁 Argument Recall:    {avg_r:.4f}")
    print(f"🏆 Argument F1-score:  {avg_f1:.4f}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate argument extraction results")
    parser.add_argument("--file", type=str, default="outputs/maven_infer_results.jsonl",
                        help="Path to inference results JSONL file")
    args = parser.parse_args()
    evaluate_arguments(args.file)
