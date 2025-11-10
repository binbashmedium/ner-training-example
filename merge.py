import json
from pathlib import Path

# ==== KONFIGURATION =====
INPUT_FOLDER = "data/raw/"    # hier liegen deine JSON Dateien
OUTPUT_JSON = "data/merged_receipts.json"
STORE_TAG = "STORE"

# ========================

def merge_receipts(input_folder):
    merged_dataset = []

    for file in Path(input_folder).glob("*.json"):
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokens_all = []
        tags_all = []

        for segment in data:  # jedes Segment = aktuelles Format
            tokens = segment["tokens"]
            tags = segment["ner_tags"]

            # STORE → O
            tags = ["O" if t == STORE_TAG else t for t in tags]

            tokens_all.extend(tokens)
            tags_all.extend(tags)

        merged_dataset.append({
            "tokens": tokens_all,
            "ner_tags": tags_all
        })

    return merged_dataset


if __name__ == "__main__":
    merged = merge_receipts(INPUT_FOLDER)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"✅ Dataset zusammengeführt und gespeichert unter: {OUTPUT_JSON}")
    print(f"📦 Anzahl Belege: {len(merged)}")
