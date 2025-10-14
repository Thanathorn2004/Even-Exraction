import json
import random
import os

# -------------------------------
# 📂 Paths
# -------------------------------
train_path = "data/maven/train_10types.json"
test_path = "data/maven/test_10types.json"

# -------------------------------
# 🧠 Load data
# -------------------------------
if not os.path.exists(train_path):
    raise FileNotFoundError(f"❌ ไม่พบไฟล์: {train_path}")

with open(train_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# -------------------------------
# 🎯 สุ่มเลือกตัวอย่าง 30 รายการจาก train
# -------------------------------
random.seed(42)
random.shuffle(data)
test_data = data[:30]

# -------------------------------
# 💾 Save เป็น test_10types.json
# -------------------------------
os.makedirs("data/maven", exist_ok=True)
with open(test_path, "w", encoding="utf-8") as f:
    json.dump(test_data, f, ensure_ascii=False, indent=2)

print(f"✅ สร้าง test set สำเร็จ: {test_path}")
print(f"📦 จำนวนตัวอย่าง: {len(test_data)}")
print(f"🧩 ตัวอย่างแรก:")
print(json.dumps(test_data[0], ensure_ascii=False, indent=2))
