import json
import os
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
import re

def clean_text(text):
    """ล้างสัญลักษณ์พิเศษและช่องว่างส่วนเกิน"""
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)
    return text

def extract_event_type(text):
    """
    ดึง event type จากข้อความ เช่น
    "<|triggerword|> explosion [Attack]" → Attack
    ถ้าไม่มี [] จะคืนเป็น 'UNK'
    """
    match = re.search(r'\[(.*?)\]', text)
    return match.group(1).strip() if match else "UNK"

def evaluate_inference(result_file):
    """คำนวณ precision, recall, f1 ของผล inference"""
    if not os.path.exists(result_file):
        raise FileNotFoundError(f"❌ ไม่พบไฟล์: {result_file}")

    gold_labels = []
    pred_labels = []

    with open(result_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            target = clean_text(data.get("target", ""))
            pred = clean_text(data.get("prediction", ""))

            gold_event = extract_event_type(target)
            pred_event = extract_event_type(pred)

            gold_labels.append(gold_event)
            pred_labels.append(pred_event)

    print(f"📊 จำนวนข้อมูลทั้งหมด: {len(gold_labels)} ตัวอย่าง")
    print("\n📈 Classification Report (Event Type):\n")
    print(classification_report(gold_labels, pred_labels, zero_division=0, digits=4))

    precision = precision_score(gold_labels, pred_labels, average='macro', zero_division=0)
    recall = recall_score(gold_labels, pred_labels, average='macro', zero_division=0)
    f1 = f1_score(gold_labels, pred_labels, average='macro', zero_division=0)

    print(f"\n🎯 Precision: {precision:.4f}")
    print(f"🔁 Recall:    {recall:.4f}")
    print(f"🏆 F1-score:  {f1:.4f}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate inference results (precision, recall, F1)")
    parser.add_argument("--file", type=str, default="outputs/maven_infer_results.jsonl",
                        help="Path to inference results JSONL file")
    args = parser.parse_args()
    evaluate_inference(args.file)
