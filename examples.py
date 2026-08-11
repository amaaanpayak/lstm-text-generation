"""
examples.py

Loads the trained char-level LSTM model (model_1_best.keras) and runs
text generation on 5 sample input texts. Results are printed to the
terminal AND written to examples.txt.

Usage:
    python examples.py

Requirements:
    - model_1_best.keras   (saved model from training)
    - book.txt             (same training corpus, needed to rebuild the
                             char <-> index vocabulary exactly as during training)
"""

import re
import string
import numpy as np
import tensorflow as tf

MODEL_PATH = "model_1_best.keras"
BOOK_PATH = "book.txt"
SEQ_LENGTH = 40          # must match training
NUM_CHARS_TO_GENERATE = 300
TEMPERATURE = 0.7
OUTPUT_FILE = "examples.txt"


# ---------------------------------------------------------------------
# Preprocessing (must exactly mirror the notebook so the vocabulary
# and char_to_idx / idx_to_char mappings line up with the trained model)
# ---------------------------------------------------------------------
def load_and_clean(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"

    start_idx = text.find(start_marker)
    end_idx = text.find(end_marker)

    if start_idx != -1:
        start_idx = text.find("\n", start_idx) + 1
        text = text[start_idx:]
    if end_idx != -1:
        text = text[:end_idx]

    return text


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s\']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_vocab():
    raw_text = load_and_clean(BOOK_PATH)
    cleaned = clean_text(raw_text)
    cleaned = cleaned[: len(cleaned) // 2]  # same halving done during training

    chars = sorted(list(set(cleaned)))
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}
    return char_to_idx, idx_to_char


# ---------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------
def sample_with_temperature(preds, temperature=0.7):
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-9) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)


def generate_text(model, seed_text, char_to_idx, idx_to_char,
                   seq_length=SEQ_LENGTH, num_chars=NUM_CHARS_TO_GENERATE,
                   temperature=TEMPERATURE):
    generated = clean_text(seed_text)
    generated = "".join(ch for ch in generated if ch in char_to_idx)

    if len(generated) < seq_length:
        generated = " " * (seq_length - len(generated)) + generated

    result = generated

    for _ in range(num_chars):
        window = result[-seq_length:]
        x_pred = np.array([[char_to_idx[ch] for ch in window]])
        preds = model.predict(x_pred, verbose=0)[0]
        next_idx = sample_with_temperature(preds, temperature)
        next_char = idx_to_char[next_idx]
        result += next_char

    return result


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    print("Loading vocabulary from book.txt ...")
    char_to_idx, idx_to_char = build_vocab()

    print(f"Loading model from {MODEL_PATH} ...")
    model = tf.keras.models.load_model(MODEL_PATH)

    sample_inputs = [
        "To be, or not to be, that is the question",
        "All the world's a stage",
        "Once upon a midnight dreary",
        "The king rode swiftly through the forest",
        "Love looks not with the eyes but with the mind",
    ]

    lines_for_file = []

    for i, seed in enumerate(sample_inputs, start=1):
        generated = generate_text(model, seed, char_to_idx, idx_to_char)

        block = (
            f"Example {i}\n"
            f"Input : {seed}\n"
            f"Output: {generated}\n"
            f"{'-' * 80}"
        )

        print(block)
        lines_for_file.append(block)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n\n".join(lines_for_file) + "\n")

    print(f"\nSaved all inputs/outputs to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()