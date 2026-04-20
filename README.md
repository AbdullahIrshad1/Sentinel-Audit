# Auditing Content Moderation AI for Bias, Adversarial Robustness & Safety

**Course:** Responsible & Explainable AI — FAST-NUCES  

---

## Environment

| Item | Detail |
|------|--------|
| **Python version** | 3.9 (Google Colab default) |
| **GPU** | Tesla T4 (Google Colab free tier) |
| **Framework** | PyTorch 2.1 + HuggingFace Transformers 4.36 |

## Repository Structure

```
├── part1.ipynb          # Part 1 – Baseline DistilBERT classifier
├── part2.ipynb          # Part 2 – Bias audit (Black vs. White cohorts)
├── part3.ipynb          # Part 3 – Adversarial attacks (evasion + poisoning)
├── part4.ipynb          # Part 4 – Mitigation techniques (reweighing, threshold opt., oversampling)
├── part5.ipynb          # Part 5 – Guardrail pipeline demonstration
├── pipeline.py          # ModerationPipeline class (3-layer: regex → model → human review)
├── requirements.txt     # Pinned dependency versions
├── .gitignore           # Excludes datasets, checkpoints, and caches
└── README.md            # This file
```

## Dataset

**Jigsaw Unintended Bias in Toxicity Classification** — downloaded from [Kaggle](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification/data).

- **Training subset:** 100,000 rows (stratified on binarised `toxic` label)
- **Evaluation subset:** 20,000 rows (held out)
- Dataset files (`.csv`) are **not** included in this repository per submission rules.

## How to Reproduce

### Option A — Google Colab (recommended)

1. Upload each notebook to Google Colab.
2. Set runtime to **GPU** (`Runtime → Change runtime type → T4 GPU`).
3. Upload `jigsaw-unintended-bias-train.csv` to your Google Drive and update the data path in `part1.ipynb` Cell 2.
4. Run notebooks **in order** (`part1` → `part2` → `part3` → `part4` → `part5`), as later parts depend on model checkpoints and evaluation data saved by earlier parts.
5. For Part 5, ensure `pipeline.py` is uploaded to the Colab working directory.

### Option B — Local environment

```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Run notebooks in order
jupyter notebook part1.ipynb
```

> **Note:** A CUDA-capable GPU is required for training. CPU execution is possible but will be significantly slower.

## Summary of Results

| Part | Key Finding |
|------|-------------|
| **Part 1** | DistilBERT baseline achieves strong AUC-ROC on the evaluation set. Optimal threshold selected based on F1 sweep. |
| **Part 2** | Bias audit reveals disparate FPR between Black-identity and White-identity cohorts, confirming known Jigsaw dataset bias. |
| **Part 3** | Character-level evasion attack achieves high ASR; label-flipping poisoning degrades model F1 and increases FNR. |
| **Part 4** | Reweighing, threshold optimisation, and oversampling each reduce fairness gaps with varying accuracy trade-offs. |
| **Part 5** | 3-layer guardrail pipeline (regex → calibrated model → human review) routes uncertain decisions for manual review. |
