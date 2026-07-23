# Legal Q&A Fine-Tuning

Fine-tunes Qwen2.5-1.5B-Instruct on a small legal Q&A dataset using QLoRA
(4-bit quantization + LoRA adapters), showing how to specialize an
open-source LLM for one domain rather than just prompting a general model.

**Note:** this is a learning/demo project. The dataset is generic legal
concept explanations, not jurisdiction-specific counsel — not intended as
a real legal-advice tool.

## Stack
- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Fine-tuning: QLoRA via `peft` + `trl` (`SFTTrainer`)
- Runtime: Google Colab (free T4 GPU)

## What it demonstrates
- Loading a base model in 4-bit for memory-efficient fine-tuning
- Building a LoRA adapter that trains ~1.2% of total parameters
- A full SFT training loop with TRL
- Before/after comparison showing the fine-tuned model adopts a more
  concise, consistent answer style versus the verbose base model

## Files
- `legal_qa_finetune.ipynb` — the full training notebook
- `data/legal_qa_dataset.json` — the 30-example training set

## Running it
Open the notebook in Google Colab, set the runtime to a T4 GPU, and run
all cells top to bottom. Training takes under a minute on the free tier.

## Example result

| | Answer |
|---|---|
| **Baseline** | Verbose, multi-paragraph explanation with some imprecise terminology |
| **Fine-tuned** | Concise, direct definition matching the training set's style |
