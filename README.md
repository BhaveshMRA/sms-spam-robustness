# How Robust Are Lightweight SMS Spam Filters to Noisy, Newer Text?

CS541 project by Bhavesh Maurya and Anuj Patel. Report: [report/Spam_Filter_Robustness_Report.pdf](report/Spam_Filter_Robustness_Report.pdf)

We test cheap filters (NB, LR, linear SVM, NB-SVM) on newer SMS and on noisy text (typos, leetspeak, slang, look-alike letters), and compare them with DistilBERT and a local Llama 3.1 8B under matched tuning budgets (6 tries per model family).

**Main finding:** the lightweight filters handle noisy and newer *spam* as well as DistilBERT, but they block many *real* messages from templates they never saw (5–11 of 17 CloveAI real templates, vs 2 for DistilBERT and 0 for the LLM), at 1/100 of DistilBERT's cost.

## Data (not included)

| Dataset | Get it |
|---|---|
| UCI SMS Spam | Hugging Face `ucirvine/sms_spam` (loaded in the notebook) |
| CloveAI | Hugging Face `CloveAI/india-spam-sms` (loaded in the notebook) |
| Super SMS Dataset (Salman et al., 2024) | Download `super_sms_dataset.csv` from [smspamresearch/spstudy](https://github.com/smspamresearch/spstudy/tree/main/Data) into this folder |

The Super dataset has no licence, so neither it nor anything derived from it (`splits/`, `e5_scores/`) is in this repo.

## Run order

1. `lightweight_spam_filter.ipynb`: load data, remove overlap, make grouped splits (`splits/`), noise check, baselines (E1), ablation (E2) and added-data experiment (E3).
2. DistilBERT, 6 tries (E4):
   `for lr in 2e-5 5e-5 1e-4; do for n in clean noisy; do python bert.py $lr $n; done; done`
3. LLM, 6 prompts (E4), needs [Ollama](https://ollama.com) with `llama3.1:8b-instruct-q4_K_M`:
   `for p in plain-0shot plain-4shot plain-8shot defined-0shot defined-4shot defined-8shot; do python llm.py $p; done`
4. Final locked test, run once (E5, E6): `python e5.py` (`python e5.py --dry` practises on validation).

| File | What it does |
|---|---|
| `noise.py` | Seen noise (typos, leet) and unseen noise (slang, Cyrillic homoglyphs) |
| `features.py` | Masking, normaliser, char n-grams, structural features, NB-SVM |
| `evaluate.py` | Splits, 1%-false-alarm cut-off, metrics, validation score |
| `e3_data.py` | Final training set (UCI + Super pool + CloveAI templates) |
| `bert.py`, `llm.py` | DistilBERT fine-tuning and LLM scoring |
| `e5.py` | Matched comparison on the locked test, with group-bootstrap intervals, speed and size |
| `results_*` | Outputs of every experiment |
