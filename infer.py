import os
import json
from doctr.io import DocumentFile
from doctr.models import ocr_predictor
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch

# ---------------------------------------
# Pfade & Einstellungen
# ---------------------------------------

IMG_DIR = "data/pictures"                  # Ordner mit Quittungsbildern
MODEL_PATH = "trained-receipt-model"               # Dein gespeichertes NER Modell

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForTokenClassification.from_pretrained(MODEL_PATH).to(device)

ocr_model = ocr_predictor(pretrained=True)


# ---------------------------------------
# OCR Funktion
# ---------------------------------------

import re

PRICE = re.compile(r".*([0-9]+[.,][0-9]{2})(\s?[A-Z])?$")
HAS_PRICE_NUM = re.compile(r"[0-9]+[.,][0-9]{2}")
AMOUNT_OR_WEIGHT = re.compile(r".*(\d+[.,]?\d*\s?(kg|g|ml|l|Stk|x|X))$", re.IGNORECASE)
IGNORE = re.compile(r"^(EC|VISA|EUR|SUMME|TOTAL|BELEG|Karte|Kartenzahlung)$", re.IGNORECASE)

def extract_lines_with_smart_merge(img_path):
    """OCR → Zeilen → kombiniert zu Artikellisten"""

    doc = DocumentFile.from_images(img_path)
    result = ocr_model(doc).export()

    raw = []  # (text, y_center)

    # ---- OCR words → Zeilen extrahieren ----
    for page in result["pages"]:
        for block in page["blocks"]:
            for line in block["lines"]:
                text = " ".join(w["value"] for w in line["words"]).strip()
                (x0, y0), (x1, y1) = line["geometry"]
                raw.append((text, (y0 + y1) / 2))

    raw.sort(key=lambda x: x[1])     # sort by y position
    merged = []
    current = ""

    def commit():
        nonlocal current
        if current.strip():
            merged.append(current.strip())
        current = ""

    for text, _ in raw:

        if IGNORE.match(text):
            commit()
            merged.append(text)
            continue

        # Preiszeile (= schließt den Artikel ab)
        if PRICE.match(text):
            current = f"{current} {text}".strip()
            commit()
            continue

        # Gewicht / Menge → anhängen (nur wenn current noch keinen Preis enthält)
        if AMOUNT_OR_WEIGHT.match(text):
            if HAS_PRICE_NUM.search(current):
                commit()                      # Artikel bereits abgeschlossen
                current = text                # neuer Artikel beginnt
            else:
                current = f"{current} {text}".strip()
            continue

        # normale Textzeile
        if current:
            # Falls aktuelle Zeile bereits Preis enthält → neue Zeile starten
            if HAS_PRICE_NUM.search(current):
                commit()
                current = text
            else:
                current = f"{current} {text}".strip()
        else:
            current = text

    commit()
    return merged



def run_ocr(img_path):
    try:
        doc = DocumentFile.from_images(img_path)
        result = ocr_model(doc).export()
        lines = []
        for page in result["pages"]:
            for block in page["blocks"]:
                for line in block["lines"]:
                    line_words = [w["value"] for w in line["words"]]  # << hier stehen die Wörter pro Zeile
                    lines.append(" ".join(line_words))
        return lines

    except Exception as e:
        print(f"⚠️ OCR Fehler bei {img_path}: {e}")
        return []



# ---------------------------------------
# Wörter → Zeilen gruppieren (basierend auf Y-Koordinate)
# ---------------------------------------

import numpy as np

def adaptive_y_threshold(words):
    """ Dynamischer Schwellenwert anhand der vertikalen Abstände """
    if len(words) < 3:
        return 0.02  # fallback

    y_positions = sorted([w["box"][0][1] for w in words])

    distances = [
        y_positions[i] - y_positions[i - 1]
        for i in range(1, len(y_positions))
    ]

    median = sorted(distances)[len(distances) // 2]

    return median * 1.0  # etwas Slack


def group_into_lines(words):

    if not words:
        return []

    # threshold bestimmen
    y_threshold = adaptive_y_threshold(words)

    # Wörter nach y sortieren
    words_sorted = sorted(words, key=lambda x: x["box"][0][1])

    lines = []
    current_line = [words_sorted[0]]

    for w in words_sorted[1:]:
        prev_y = current_line[-1]["box"][0][1]
        cur_y = w["box"][0][1]

        if abs(cur_y - prev_y) < y_threshold:
            current_line.append(w)
        else:
            lines.append(current_line)
            current_line = [w]

    lines.append(current_line)

    print(f"📐 adaptive y-threshold = {y_threshold:.4f}")

    # Jede Zeile nach X sortieren und Wörter zusammenfügen
    return [
        " ".join(
            w["text"] for w in sorted(line, key=lambda x: x["box"][0][0])
        )
        for line in lines
    ]





# ---------------------------------------
# Modell Prediction
# ---------------------------------------

def extract_items_from_lines(lines):
    items = []
    current_item = {"name": ""}

    for line in lines:
        print(f"\n➡️ MODEL INPUT: \"{line}\"")

        encoded = tokenizer(
            line.split(),               # <-- wichtig: echte Wörter behalten!
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=64,              # <-- wie von dir gefordert
            is_split_into_words=True
        ).to(device)

        with torch.no_grad():
            output = model(**encoded)

        logits = output.logits[0]
        predictions = torch.argmax(logits, dim=-1).cpu().numpy()

        word_ids = encoded.word_ids()
        input_ids = encoded["input_ids"][0].cpu().numpy()

        last_word_id = None
        reconstructed_words = []

        # Mapping: Subtokens wieder in Wörter zusammenbauen
        for token_id, word_id in zip(input_ids, word_ids):
            if word_id is None:
                continue

            token = tokenizer.convert_ids_to_tokens(int(token_id))

            # Word reconstruction: nicht jeden subtoken einzeln verwenden
            if word_id != last_word_id:
                reconstructed_words.append(token)
            else:
                if token.startswith("##"):
                    reconstructed_words[-1] += token[2:]
                else:
                    reconstructed_words[-1] += token

            last_word_id = word_id

        # Jetzt haben wir reconstructed_words (richtige Wörter)
        for word, pred_id in zip(reconstructed_words, predictions):
            label = model.config.id2label.get(int(pred_id), "O")

            # Debug-Ausgabe
            if label != "O":
                print(f"  🔎 Word: '{word}' → {label}")

            if label == "ITEM_NAME":
                current_item["name"] += f" {word}"

            elif label == "ITEM_AMOUNT":
                current_item["amount"] = word

            elif label == "ITEM_UNIT":
                current_item["unit"] = word

            elif label in ("ITEM_PRICE", "ITEM_TOTAL"):
                current_item["price"] = word

                # 🟢 Item abschließen
                current_item["name"] = current_item["name"].strip()
                items.append(current_item)

                # neues beginnen
                current_item = {"name": ""}

            elif label == "SUM":
                current_item["sum"] = word  # für total_sum später

    # letztes offenes Item sichern
    if current_item.get("name") or current_item.get("price"):
        current_item["name"] = current_item["name"].strip()
        items.append(current_item)

    return items



# ---------------------------------------
# MAIN Pipeline
# ---------------------------------------

if __name__ == "__main__":

    for filename in os.listdir(IMG_DIR):
        if not filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            continue

        img_path = os.path.join(IMG_DIR, filename)
        print(f"📄 Verarbeite: {filename}")

        lines = extract_lines_with_smart_merge(img_path)
        for l in lines:
            print(l)
        if not lines:
            print("⚠️ Keine OCR Wörter erkannt — Bild wird übersprungen.")
            continue


        items = extract_items_from_lines(lines)

         #Summen optional aus den erkannten Items berechnen
       total_sum = sum(float(i.get("total", 0)) for i in items if i.get("total"))

        receipt_json = {
           "items": items,
            "total_sum": f"{total_sum:.2f}"
        }

       print(json.dumps(receipt_json, indent=2, ensure_ascii=False))
       print("-" * 60)

