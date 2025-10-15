# 🧩 COFFEE-MAVEN-10TYPES: Event Extraction using T5-base

> **By Thanathorn Tumsiri, Namthip Srisan**
> Faculty of Engineering, Kasetsart University Sriracha Campus  
> GitHub: [Thanathorn2004](https://github.com/Thanathorn2004)

---

<div align="center">
<img src="assets/system_overview.png" width="700">
</div>

---

## 🌍 Project Overview / ภาพรวมของโปรเจกต์

This project focuses on **Event Extraction** using the **T5-base** model, fine-tuned on a custom dataset derived from the **MAVEN dataset** (10 event types).  
The goal is to automatically detect and classify event types in sentences with high precision and recall.

โครงงานนี้เป็นการพัฒนาโมเดล **ตรวจจับเหตุการณ์ (Event Extraction)**
โดยใช้ **โมเดล T5-base** ที่ถูกปรับแต่ง (Fine-tune) ด้วยชุดข้อมูล **MAVEN** (10 ประเภทของเหตุการณ์)
เพื่อให้ระบบสามารถจำแนกประเภทของเหตุการณ์จากข้อความได้อย่างถูกต้องและแม่นยำ

---

## 📚 Event Types (10 ประเภทของเหตุการณ์)

1. Attack
2. Catastrophe
3. Killing
4. Process_start
5. Process_end
6. Competition
7. Causation
8. Hostile_encounter
9. Motion
10. Social_event

---

## 🧠 System Overview / ภาพรวมระบบ

<div align="center">
<img src="assets/system_flow.png" width="650">
</div>

### 🧩 System Workflow / ขั้นตอนหลักของระบบ
1. **Data Preprocessing** – เตรียมและทำความสะอาดข้อมูล
2. **Tokenization** – แปลงข้อความเป็น token
3. **Model Training** – เทรนโมเดล T5-base ด้วยข้อมูล 10 ประเภทเหตุการณ์
4. **Evaluation** – ประเมินผลด้วย F1, Precision, Recall
5. **Event Difficulty Analysis** – วิเคราะห์ event type ที่ทำนายได้ง่าย/ยากที่สุด

---

## ⚙️ Environment Setup / การติดตั้งสภาพแวดล้อม

### Step 1: Create and Activate Virtual Environment
```bash
cd COFFEE-master
python -m venv .venv310
.\.venv310\Scripts\activate      # Windows


### Step 2: ติดตั้งไลบรารีทั้งหมด
```bash
pip install torch transformers scikit-learn pandas numpy tqdm matplotlib

Parameter Customization / การปรับพารามิเตอร์ก่อนรัน
1. config/config_maven_seq2seq.json
ไฟล์หลักสำหรับตั้งค่าพารามิเตอร์ก่อนเทรน:
{
  "dataset": "maven",
  "train_file": "data/maven/train_10types.json",
  "dev_file": "data/maven/valid.json",
  "test_file": "data/maven/test_10types.json",
  "finetune_dir": "outputs/maven_t5_base_mini",
  "model_name": "t5-base",
  "max_length": 512,
  "batch_size": 4,
  "eval_batch_size": 4,
  "learning_rate": 5e-4,
  "num_train_epochs": 3,
  "weight_decay": 0.01,
  "seed": 42
}

2. train_generator_mini.py
ไฟล์เทรนหลักที่อ่านค่าจาก config โดยอัตโนมัติ
from src.utils import load_config
config = load_config("config/config_maven_seq2seq.json")

ถ้าอยากเก็บผลเทรนแยกกัน:
แก้บรรทัดในไฟล์ config ก่อนเทรน เช่น
"finetune_dir": "outputs/maven_t5_lr3e-4"

3. evaluate_f1_maven.py
ไฟล์ใช้ประเมินผล F1 / Precision / Recall
MODEL_DIR = "outputs/maven_t5_base_mini/maven_t5_10types_lr5e-4"
DATA_FILE = "data/maven/valid.json"
ผลลัพธ์จะถูกเก็บในโฟลเดอร์นี้โดยอัตโนมัติหลังเทรนเสร็จ

 How to Run / วิธีการรันโค้ด
Step 1: Generate Data
python src/generate_data.py --config config/config_maven_seq2seq.json

Step 2: Train Model
python src/train_generator_mini.py

Step 3: Evaluate (Validation)
python src/evaluate_f1_maven.py

Step 4: Evaluate (Test Set)
python src/evaluate_testset.py