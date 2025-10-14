import json
import pandas as pd
from pathlib import Path

# ===== PATH =====
DATA_PATH = Path("data/maven/train_10types.json")
OUTPUT_TXT = Path("outputs/maven_10types_selected.txt")
OUTPUT_XLSX = Path("outputs/maven_10types_selected.xlsx")

def main():
    # ===== โหลดข้อมูล =====
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"❌ ไม่พบไฟล์ {DATA_PATH}")

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"✅ Loaded {len(data)} samples from {DATA_PATH}")

    # ===== สร้างรายการประเภททั้งหมด =====
    event_types = sorted(set(d["target"] for d in data))
    print("\n=== 📋 Event Type Menu ===")
    for i, t in enumerate(event_types, 1):
        print(f"{i:2d}. {t}")
    print(" 0. 🔹 Show all types")

    # ===== รับค่าที่ผู้ใช้เลือก =====
    try:
        choice = int(input("\n👉 Choose event type number (0 for all): "))
    except ValueError:
        print("⚠️ Invalid input. Please enter a number.")
        return

    if choice == 0:
        selected_data = data
        print("\n📋 Showing ALL samples...\n")
    elif 1 <= choice <= len(event_types):
        selected_type = event_types[choice - 1]
        selected_data = [d for d in data if d["target"] == selected_type]
        print(f"\n🔍 Showing samples for: {selected_type} ({len(selected_data)} found)\n")
    else:
        print("⚠️ Invalid choice.")
        return

    # ===== แสดงผลในเทอร์มินัล =====
    for i, d in enumerate(selected_data, 1):
        print(f"{i:03d}. INPUT : {d['input']}")
        print(f"     TARGET: {d['target']}")
        print("-" * 100)

    # ===== บันทึกเป็นไฟล์ =====
    OUTPUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        for i, d in enumerate(selected_data, 1):
            f.write(f"{i:03d}. INPUT : {d['input']}\n")
            f.write(f"     TARGET: {d['target']}\n")
            f.write("-" * 100 + "\n")

    df = pd.DataFrame(selected_data)
    df.index = df.index + 1
    df.to_excel(OUTPUT_XLSX, index_label="No.", engine="openpyxl")

    print(f"\n💾 Saved results to:\n  • {OUTPUT_TXT}\n  • {OUTPUT_XLSX}")
    print("✨ เปิดดูไฟล์ Excel ได้เลยเพื่อดูข้อมูลแบบตารางสวย ๆ")

if __name__ == "__main__":
    main()
