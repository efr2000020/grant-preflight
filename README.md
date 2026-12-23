# grant-preflight
Agentic Workflow Copilot for reviewing grant and scholarship applications (Fall 2026).

## QLoRA Fine-Tuning (`Qwen2.5-3B`)

The fine-tuned LoRA adapter weights are hosted on Hugging Face:
- **Model Weights:** [Amrk0912/grant-preflight-qwen2.5-3b-qlor](https://huggingface.co/Amrk0912/grant-preflight-qwen2.5-3b-qlor)
- **Training & Inference Notebook:** `notebooks/finetune_qlora.ipynb`
- **Dataset Splits:** `data/finetune/splits/`
- **Evaluation Outputs:** `outputs/checker_eval.json`

### Evaluation Results (Base vs. Fine-Tuned)

| Metric | Base (`Qwen2.5-3B`) | Fine-Tuned (QLoRA) |
| :--- | :---: | :---: |
| **Accuracy** | 67.1% | **84.8%** |
| **Macro-F1** | 0.659 | **0.844** |
| **Overconfidence** | 27.8% | **5.1%** |