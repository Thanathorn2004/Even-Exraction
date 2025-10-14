import json

def _load_json_or_jsonl(path):
    """โหลดข้อมูลจากไฟล์ .json หรือ .jsonl"""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            for line in f:
                data.append(json.loads(line))
        else:
            data = json.load(f)
    return data

class MAVENDataset:
    def __init__(self, tokenizer, file_path, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = _load_json_or_jsonl(file_path)

        # เก็บ event type ทั้งหมดจาก dataset
        self.event_type_set = set()
        for doc in self.data:
            for event in doc.get("events", []):
                self.event_type_set.add(event.get("type", "UNK"))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """ดึงข้อมูล 1 instance ตาม index"""
        return self.data[idx]

    def encode_sentence(self, sentence_tokens):
        """tokenizer sentence (list of tokens -> ids)"""
        return self.tokenizer(
            sentence_tokens,
            is_split_into_words=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
