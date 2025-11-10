import json
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer
)

MODEL_NAME = "bert-base-multilingual-cased"
DATA_FILE = "data/dataset.json"

label_list = ["O", "ITEM_NAME", "ITEM_AMOUNT", "ITEM_UNIT", "ITEM_PRICE", "ITEM_TOTAL", "SUM"]
label2id = {label: i for i, label in enumerate(label_list)}
id2label = {i: label for label, i in label2id.items()}


# ------------------------------------------------------------------------
# FIX: Ensure labels match number of tokens
# ------------------------------------------------------------------------
def normalize_line(line):
    tokens = line["text"].split()
    labels = line["labels"]

    # Wenn labels keine Liste ist → Liste erzeugen
    if not isinstance(labels, list):
        labels = [labels]

    # Labels zu wenig → auffüllen mit "O"
    if len(labels) < len(tokens):
        labels = labels + ["O"] * (len(tokens) - len(labels))

    # Labels zu viele → abschneiden
    if len(labels) > len(tokens):
        labels = labels[:len(tokens)]

    return tokens, [label2id[l] for l in labels]


# ------------------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------------------
tokens = []
labels = []

with open(DATA_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

for receipt in data:
    for line in receipt["lines"]:
        t, l = normalize_line(line)
        tokens.append(t)
        labels.append(l)

# Jetzt haben ALLE Einträge die gleiche Struktur (list of lists)
dataset = Dataset.from_dict({
    "tokens": tokens,
    "ner_tags": labels
})


# ------------------------------------------------------------------------
# TOKENIZE + ALIGN LABELS
# ------------------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_and_align_labels(example):
    tokenized = tokenizer(
        example["tokens"],
        truncation=True,
        is_split_into_words=True,
        padding="max_length",
        max_length=64,
    )

    word_ids = tokenized.word_ids()
    aligned_labels = []

    for word_id in word_ids:
        if word_id is None:
            aligned_labels.append(-100)
        else:
            aligned_labels.append(example["ner_tags"][word_id])

    tokenized["labels"] = aligned_labels
    return tokenized


tokenized_ds = dataset.map(tokenize_and_align_labels, batched=False)

data_collator = DataCollatorForTokenClassification(tokenizer)


# ------------------------------------------------------------------------
# TRAIN MODEL
# ------------------------------------------------------------------------
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id,
)

training_args = TrainingArguments(
    output_dir="./trained-receipt-model",
    per_device_train_batch_size=8,
    num_train_epochs=5,
    learning_rate=3e-5,
    logging_steps=20,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds,
    data_collator=data_collator,
)

trainer.train()

model.save_pretrained("./trained-receipt-model")
tokenizer.save_pretrained("./trained-receipt-model")

print("✅ Training abgeschlossen!")
