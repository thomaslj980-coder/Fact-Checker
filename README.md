[README.md](https://github.com/user-attachments/files/29088770/README.md)
# Wikipedia Fact Checker

A local fact-checking pipeline that verifies claims against live Wikipedia content. Given a natural language claim, the system searches Wikipedia, retrieves the most semantically relevant evidence sentences, and returns a verdict of **SUPPORTS**, **REFUTES**, or **NOT ENOUGH INFO** with a confidence score.

---

## How It Works

1. **Entity extraction** — pulls the main subject from the claim to build a focused Wikipedia search query
2. **Wikipedia retrieval** — searches Wikipedia via the MediaWiki API and fetches full page text for the top results
3. **Semantic retrieval** — uses `all-MiniLM-L6-v2` (Sentence Transformers) to rank sentences by semantic similarity to the claim
4. **Verdict classification** — passes the top evidence sentences through a fine-tuned RoBERTa model that outputs SUPPORTS / REFUTES / NOT ENOUGH INFO
5. **Reranking** — combines verifier confidence, retrieval similarity, and a lexical overlap boost into a final score; issues a verdict only if the score clears a confidence threshold

---

## Project Structure

```
├── Roberta_Final.ipynb       # Fine-tuning RoBERTa on the FEVER dataset
├── Wiki_Assist_Final.ipynb   # End-to-end fact-checking inference pipeline
└── roberta_fever_final/      # Saved model weights and tokenizer (local)
```

---

## Model

The verifier is `roberta-base` fine-tuned on the [FEVER dataset](https://fever.ai/) (v1.0) for 3-class natural language inference.

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 92.8%  |
| F1        | 92.7%  |
| Precision | 92.9%  |
| Recall    | 92.8%  |

**Training setup:**
- 40,000 training examples, 5,000 dev examples (shuffled subsets of FEVER v1.0)
- 3 epochs, learning rate `2e-5`, weight decay `0.01`, batch size 16
- Mixed precision (fp16) enabled
- Best checkpoint selected by weighted F1

---

## Requirements

```
torch
transformers
datasets
sentence-transformers
scikit-learn
wikipedia-api
requests
nltk
numpy
```

Install with:

```bash
pip install torch transformers datasets sentence-transformers scikit-learn wikipedia-api requests nltk numpy
```

A CUDA-capable GPU is recommended for training. The inference pipeline will fall back to CPU automatically if no GPU is available.

---

## Usage

### Training the model

Open and run `Roberta_Final.ipynb`. The notebook will:
- Download the FEVER dataset and Wikipedia pages via HuggingFace `datasets`
- Build a claim-evidence dataset with gold evidence sentences
- Fine-tune `roberta-base` and save the best checkpoint

To save the model after training, uncomment the save block at the bottom of the notebook.

### Running the fact checker

Open `Wiki_Assist_Final.ipynb`. Make sure `roberta_fever_final/` is in the same directory, then run all cells. Two modes are available:

**Batch demo:**
```python
demo_claims = ["Minecraft is a popular game."]
for c in demo_claims:
    r = fact_check(c)
    print_result(r)
```

**Interactive:**
```python
claim = input("Type a claim to fact-check: ").strip()
r = fact_check(claim)
print_result(r)
```

---

## Hardware Used

- CPU: AMD Ryzen 7 7800X3D
- GPU: Nvidia RTX 4080 Super

---

## Known Limitations

- Entity extraction uses a regex heuristic and may miss single-word proper nouns (e.g. "Pluto", "Einstein") or misfire on sentence-initial capitals
- Verdict quality depends on Wikipedia coverage — obscure claims may return NOT ENOUGH INFO due to sparse retrieval rather than genuine ambiguity
- The model was trained on FEVER's gold evidence sentences, which are cleaner than real-world Wikipedia text; performance may vary on niche or contested topics
