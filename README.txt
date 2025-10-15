=============================================
COFFEE-MAVEN-10TYPES: EVENT EXTRACTION PROJECT
By Thanathorn Tumsiri , Namthip Srisan
Kasetsart University, Sriracha Campus
=============================================

1. PROJECT DESCRIPTION
   This project uses the T5-base model for event extraction
   trained on a subset of the MAVEN dataset (10 event types).

2. SETUP INSTRUCTIONS
   - Open terminal in project folder
   - Create virtual environment:
         python -m venv .venv310
         .\.venv310\Scripts\activate
   - Install dependencies:
         pip install torch transformers scikit-learn pandas numpy tqdm matplotlib

3. HOW TO RUN
   (1) Generate data:
         python src/generate_data.py --config config/config_maven_seq2seq.json
   (2) Train the model:
         python src/train_generator_mini.py
   (3) Evaluate F1 score:
         python src/evaluate_f1_maven.py
   (4) Evaluate Test Set:
         python src/evaluate_testset.py

4. PARAMETER CUSTOMIZATION
   Edit file: config/config_maven_seq2seq.json
   Example:
        "learning_rate": 5e-4
        "num_train_epochs": 3
        "batch_size": 4

   To test different learning rates:
        1e-4, 3e-4, 5e-4

   To change output folder:
        "finetune_dir": "outputs/maven_t5_lr3e-4"

   After training, update evaluate_f1_maven.py:
        MODEL_DIR = "outputs/maven_t5_lr3e-4"

5. OUTPUT FILES
   - Trained model: outputs/maven_t5_base_mini/
   - Results CSV: results/event_difficulty_results.csv
   - Graphs: assets/train_val_loss.png

6. CONTACT
   Author: Thanathorn Tumsiri , Namthip Srisan
   Email: thanathorn.tu@ku.th
   GitHub: https://github.com/Thanathorn2004
=============================================
