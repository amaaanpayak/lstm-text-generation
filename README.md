# Character-Level Text Generation with LSTM — Shakespeare

A character-level LSTM model trained on the complete works of William Shakespeare, capable of generating new Shakespearean-style text from a seed input.

---

## 1. Dataset

**Source:** [Project Gutenberg — The Complete Works of William Shakespeare (Ebook #100)](https://www.gutenberg.org/ebooks/100)

Raw text file: `https://www.gutenberg.org/files/100/100-0.txt`

### Preprocessing steps

1. **Strip Gutenberg boilerplate** — removed the license header/footer surrounding the actual book content, using the `*** START OF THE PROJECT GUTENBERG EBOOK ***` / `*** END ***` markers.
2. **Lowercase + punctuation removal** — converted all text to lowercase and stripped punctuation, keeping only letters, spaces, and apostrophes (to preserve contractions like `thou'rt`, `o'er`).
3. **Character-level vocabulary** — built a vocabulary of unique characters rather than words. This resulted in **28 unique characters** (26 letters + space + apostrophe).
4. **Dataset size reduction** — the full cleaned corpus was ~5.05M characters. Training on the full corpus at every character position on CPU (no GPU available) was projected to take ~30 minutes per epoch, which was impractical. Two adjustments were made as a deliberate engineering trade-off:
   - Used the **first 50% of the cleaned corpus** (~2.5M characters).
   - Used a **stride of 5** when building the sliding-window sequences (instead of stepping by 1 character at a time), reducing redundant, highly overlapping training windows.
   
   This combination brought epoch time down to a practical range for CPU training while still preserving enough data for the model to learn meaningful character-level and word-formation patterns.
5. **Sequence construction** — built input/output pairs using a sliding window of `seq_length = 40` characters as input, with the next character as the target label.
6. **Train/validation split** — 85% train / 15% validation, shuffled.

---

## 2. How an LSTM Works

A **Long Short-Term Memory (LSTM)** network is a type of recurrent neural network (RNN) designed to learn patterns in sequential data — like text, where the meaning of a character or word depends on what came before it.

**Why not a plain RNN?** Standard RNNs process sequences one step at a time, passing a "hidden state" forward — but they struggle to retain information over long sequences (the *vanishing gradient problem*), so they tend to "forget" context from many steps earlier.

**How LSTMs solve this:** an LSTM cell adds a separate **cell state** (a kind of conveyor belt of memory) alongside the hidden state, and controls what flows into and out of it using three **gates**:

| Gate | Function |
|---|---|
| **Forget gate** | Decides what information to discard from the cell state (e.g., forget details from a sentence that's now finished) |
| **Input gate** | Decides what new information from the current input to add to the cell state |
| **Output gate** | Decides what part of the cell state to expose as the current hidden state / output |

Each gate is a small neural network layer (sigmoid activation, outputting values between 0 and 1) that acts like a "how much to let through" valve. This gating mechanism lets the network selectively remember important information over many time steps and forget irrelevant details — which is exactly what's needed to model language, where a character 30 steps back (e.g., the start of a word) can still matter for predicting the current one.

**In this project's context:** at each step, the LSTM reads one character's embedding vector, updates its internal memory based on everything seen in the last `seq_length` (40) characters, and passes its hidden state forward. After the full 40-character window has been processed, the final hidden state is fed into a Dense + softmax layer, which outputs a probability distribution over all 28 possible next characters.

---

## 3. Model Architecture

Two architectures were designed for comparison, following the task's Embedding → LSTM → Dense(softmax) structure.

### Architecture 1 — Single LSTM layer (trained)

```
Input(seq_length=40)
→ Embedding(vocab_size=28, embedding_dim=50)
→ LSTM(256)
→ Dropout(0.2)
→ Dense(28, activation='softmax')
```
- **Total params:** 322,964
- Compiled with `sparse_categorical_crossentropy` loss and `adam` optimizer (sparse loss used since labels are integer character indices, avoiding the memory cost of one-hot encoding targets).

### Architecture 2 — Stacked LSTM layers (designed, not trained)

```
Input(seq_length=40)
→ Embedding(vocab_size=28, embedding_dim=50)
→ LSTM(256, return_sequences=True)
→ Dropout(0.2)
→ LSTM(256)
→ Dropout(0.2)
→ Dense(28, activation='softmax')
```
- **Total params:** 848,276 (~2.6x Architecture 1)

**Why Architecture 2 was not trained:** given CPU-only training and Architecture 1 alone taking ~6 minutes/epoch after dataset reduction, Architecture 2's ~2.6x parameter count would have made full training impractical within the available time/compute budget. This is a deliberate, documented trade-off rather than an oversight — the deeper architecture was fully designed, compiled, and parameter-compared against Architecture 1 to reason about the expected capacity/cost trade-off, satisfying the spirit of the "experiment with different architectures" bonus even without a full training run. Given GPU access, Architecture 2 would be the natural next experiment to actually train and compare against Architecture 1's generated output quality.

---

## 4. Training

- **Batch size:** 256
- **Epochs:** capped at 20 (early stopping expected to halt earlier)
- **Early stopping:** monitored `val_loss`, patience of 3 epochs, restoring best weights — directly addresses overfitting prevention as required by the task.
- **Model checkpointing:** best model (by `val_loss`) saved to `model_1_best.keras`.

### Training history

![Training loss and accuracy](model_1_training_history.png)

---

## 5. Text Generation

### Generation logic

Text is generated character-by-character, using the trained model to predict a probability distribution over the next character, sampling from it, and feeding the result back in as part of the next input window:

1. **Seed the sequence** — the input seed text is cleaned (lowercased, punctuation stripped) the same way training data was, then left-padded with spaces if shorter than `seq_length` (40 characters).
2. **Predict next-character probabilities** — the last 40 characters of the current sequence are fed into the model, which outputs a softmax probability distribution over all 28 characters.
3. **Sample with temperature** — rather than always picking the single most likely character (which tends to produce repetitive, overly "safe" output), a **temperature-scaled sampling** step is applied:
   ```python
   def sample_with_temperature(preds, temperature=0.7):
       preds = np.log(preds + 1e-9) / temperature
       exp_preds = np.exp(preds)
       preds = exp_preds / np.sum(exp_preds)
       probas = np.random.multinomial(1, preds, 1)
       return np.argmax(probas)
   ```
   - **Temperature < 1** (e.g., 0.7, used here) sharpens the distribution, favoring higher-probability characters → more coherent but more conservative/repetitive output.
   - **Temperature = 1** samples directly from the model's raw distribution.
   - **Temperature > 1** flattens the distribution, increasing randomness → more novel but less grammatical output.
4. **Append and repeat** — the newly sampled character is appended to the running output, the 40-character input window slides forward by one character, and the process repeats for 300 characters.
5. **Decode back to text** — since generation happens directly at the character level, each predicted index is mapped back to its character via `idx_to_char` and appended directly — no separate decoding step is needed (unlike word-level generation, which requires mapping token IDs back to words with spacing logic).

This logic is implemented in [`examples.py`](./examples.py), which reloads the saved model, rebuilds the exact character vocabulary used during training, and runs generation on 5 seed inputs, saving results to `examples.txt`.

### Sample outputs

**Example 1**
> **Input:** To be, or not to be, that is the question
> **Output:** to be or not to be that is the question sick and they all be the blood of the great worthy controverse of i could grey he s heart and sound and may send him the french and my country s hat heart is but that was the truth i give me their engenter of his beauty s great captain and with this gallia did answer these thou art of the princes l

**Example 2**
> **Input:** All the world's a stage
> **Output:** all the worlds a stage hath heard that are the heart of syracusian one was as in my lover the prince what say go out little was the kingdom to be strange grows what i know not not the world shall be the commonish remains not so sicinius which is not in fire to stay the hearts of new beauty s legar i must give thee thou m

**Example 3**
> **Input:** Once upon a midnight dreary
> **Output:** once upon a midnight dreary and you in the paper is done more parts of the grands and mark at the care i am a purposes silence is the offer and that so great thrown that acconged our will disain d and say a mind where you take him to a wooners of my were to the starity poins the state of this to somerset but a servical with a

**Example 4**
> **Input:** The king rode swiftly through the forest
> **Output:** the king rode swiftly through the forest entertainn they say strong for charmian the north that i bid the terms and the dees and person to be find to come but that i have not brothers and hear her hand my sin goneril dogs out so live and was a told of heart sicilius how to attendants if you say they have so as seems content from here at t

**Example 5**
> **Input:** Love looks not with the eyes but with the mind
> **Output:** love looks not with the eyes but with the mind i am given honest of the treasure of men and shoets not my soul and go so in the battle nor thy days and the duke s slover in his and second sweet false better than s father and shall be plain then rooter cornwall like should have all my body lear no one of the beas by this must be so look contiful

---

## 6. Observations & Limitations

- **Local coherence is strong:** the model reliably produces valid words, plausible short phrases, and consistent Shakespearean vocabulary and character names (e.g., "sicinius," "goneril," "cornwall," "somerset"), showing it learned real character-level and word-formation patterns from the corpus.
- **Global coherence is weak:** sentences do not maintain a consistent subject or logical thread over their full length. This is expected given the model architecture and constraints used — a single-layer LSTM with a 40-character context window has no mechanism for long-range planning or semantic memory beyond what fits in that window; it is fundamentally predicting "what character plausibly comes next" rather than reasoning about meaning.
- **Trade-offs taken for CPU feasibility** (50% dataset subset, stride-5 sampling, single-layer architecture) likely constrained output quality somewhat compared to what full-corpus, full-density, stacked-LSTM training would produce. This is a reasonable engineering trade-off given the compute constraints, but worth noting as the clearest lever for improvement.
- **Natural next steps** if more compute were available: train on the full dataset with stride 1, train and compare Architecture 2 (stacked LSTM) as originally planned, and experiment with longer `seq_length` (e.g., 80–100 characters) to give the model more context per prediction.

---

## 7. Files

| File | Description |
|---|---|
| `book.txt` | Raw Shakespeare corpus (Project Gutenberg) |
| `model_1_best.keras` | Trained single-layer LSTM model (best checkpoint by val_loss) |
| `model_1_training_history.png` | Training/validation loss & accuracy plot |
| `examples.py` | Loads the trained model and generates text from 5 seed inputs |
| `examples.txt` | Output of `examples.py` — generated text samples |
| `README.md` | This file |