import os
os.environ["USE_WEASYPRINT"] = "0"

import time
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch

from doctr.io import DocumentFile
import doctr.models as doctr_models


# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------
IMG_DIR = "data/pictures"
MODEL_PATH = "model"

# ---------------------------------------------------
# OCR SETUP
# ---------------------------------------------------
ocr_engine = doctr_models.ocr_predictor(
    det_arch='db_resnet50',
    reco_arch='crnn_vgg16_bn',
    pretrained=True
)


# ---------------------------------------------------
# OCR: Wörter + Bounding Boxes holen
# ---------------------------------------------------
def run_ocr(image_path):
    doc = DocumentFile.from_images(image_path)
    result = ocr_engine(doc)

    words = []
    for block in result.pages[0].blocks:
        for line in block.lines:
            for w in line.words:
                words.append({
                    "text": w.value,
                    "box": w.geometry   # (x0, y0), (x1, y1)
                })

    return words


# ---------------------------------------------------
# Wörter zu Zeilen gruppieren (per Y-Koordinate)
# ---------------------------------------------------
def group_into_lines(words, y_threshold=0.015):
    # Y aufsteigend sortieren
    words = sorted(words, key=lambda x: x["box"][0][1])

    lines = []
    current_line = [words[0]]

    for w in words[1:]:
        prev_y = current_line[-1]["box"][0][1]
        cur_y = w["box"][0][1]

        if abs(cur_y - prev_y) < y_threshold:
            current_line.append(w)  # gleiche Zeile
        else:
            lines.append(current_line)
            current_line = [w]

    lines.append(current_line)

    # innerhalb der Zeile links → rechts sortieren
    return [
        [w["text"] for w in sorted(line, key=lambda x: x["box"][0][0])]
        for line in lines
    ]


# ---------------------------------------------------
# NER MODEL LOADING
# ---------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH)


# ---------------------------------------------------
# NER AUSFÜHREN AUF ZEILEN
# ---------------------------------------------------
def run_ner_on_lines(lines):
    extracted_items = []
    total_sum = None

    for tokens in lines:
        enc = tokenizer(tokens, return_tensors="pt", is_split_into_words=True)
        pred = torch.argmax(model(**enc).logits, dim=-1)[0]
        labels = [model.config.id2label[i] for i in pred.tolist()]

        # Wenn Zeile kein Item enthält → skip
        if "ITEM_NAME" not in labels and "SUM" not in labels:
            continue

        if "SUM" in labels:
            # letzter Preis in der Zeile wird als SUM interpretiert
            total_sum = next((tok for tok, lbl in zip(tokens, labels) if lbl == "SUM"), None)
            continue

        # Werte extrahieren
        item = {
            "name": None,
            "amount": None,
            "unit": None,
            "price": None,
            "total": None,
        }

        for tok, lbl in zip(tokens, labels):
            if lbl == "ITEM_NAME":
                item["name"] = tok if item["name"] is None else item["name"] + " " + tok
            elif lbl == "ITEM_AMOUNT":
                item["amount"] = tok
            elif lbl == "ITEM_UNIT":
                item["unit"] = tok
            elif lbl == "ITEM_PRICE":
                # wenn erster PRICE → "price"
                if item["price"] is None:
                    item["price"] = tok
                else:
                    # zweiter PRICE → total (falls auf bon vorhanden)
                    item["total"] = tok

        if item["name"]:
            extracted_items.append(item)

    return extracted_items, total_sum


# ---------------------------------------------------
# MAIN LOOP
# ---------------------------------------------------
if __name__ == "__main__":
    print("\n📄 Starte OCR + NER Pipeline...")

    for file in os.listdir(IMG_DIR):
        if not file.lower().endswith((".png", ".jpg", ".jpeg")):
            continue

        img_path = os.path.join(IMG_DIR, file)
        print(f"\n🖼 Datei: {file}")

        start = time.time()
        words = run_ocr(img_path)
        lines = group_into_lines(words)
        items, total_sum = run_ner_on_lines(lines)
        runtime = time.time() - start

        result = {
            "items": items,
            "total_sum": total_sum
        }

        print(result)
        print(f"\n⏱ Gesamtzeit: {runtime:.2f}s")
