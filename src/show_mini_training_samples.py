import json

# ✅ path ไปยังไฟล์ที่คุณใช้เทรน (200 ประโยคแรก)
data_path = "data/processed/train.json"

# โหลดข้อมูลและอ่านเฉพาะ 200 ตัวอย่างแรก
with open(data_path, "r", encoding="utf-8") as f:
    data = [json.loads(line) for line in f.readlines()[:200]]

# แสดงตัวอย่าง 10 ตัวแรกเพื่อดูคร่าว ๆ
for i, d in enumerate(data[:10], 1):
    print(f"{i}. INPUT: {d['input']}")
    print(f"   TARGET: {d['target']}")
    print("-" * 100)
