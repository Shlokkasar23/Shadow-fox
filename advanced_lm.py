import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM
import gradio as gr
import os

# Disable symlink warning on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Load pretrained model and tokenizer
mlm_model_name = "emilyalsentzer/Bio_ClinicalBERT"
mlm_tokenizer = AutoTokenizer.from_pretrained(mlm_model_name)
mlm_model = AutoModelForMaskedLM.from_pretrained(mlm_model_name)

# Prediction function (supports multiple [MASK]s with strict filtering)
def predict_masked(text, top_k=5):
    try:
        inputs = mlm_tokenizer(text, return_tensors="pt")
        mask_token_indices = torch.where(inputs["input_ids"] == mlm_tokenizer.mask_token_id)[1]

        with torch.no_grad():
            outputs = mlm_model(**inputs)

        logits = outputs.logits
        results = []

        for i, mask_index in enumerate(mask_token_indices):
            mask_token_logits = logits[0, mask_index, :].clone()

            # Mask out unwanted tokens BEFORE top-k
            vocab_size = mask_token_logits.size(-1)
            bad_token_ids = set([
                mlm_tokenizer.pad_token_id,
                mlm_tokenizer.unk_token_id,
                mlm_tokenizer.cls_token_id,
                mlm_tokenizer.sep_token_id,
            ])

            for tok_id in range(vocab_size):
                decoded = mlm_tokenizer.decode([tok_id]).strip().replace("##", "")
                if (
                    tok_id in bad_token_ids
                    or decoded == ""
                    or all(c in ".,;:!?|/\\-_=+()*&^%$#@~`" for c in decoded)
                ):
                    mask_token_logits[tok_id] = -float("inf")

            top = torch.topk(mask_token_logits, top_k, dim=-1)

            lines = []
            for token_id, prob in zip(top.indices, top.values):
                token = mlm_tokenizer.decode([token_id]).strip().replace("##", "")
                if token:
                    lines.append(f"{token} ({prob.item():.4f})")

            if not lines:
                results.append(f"[MASK {i+1}] → No clean predictions.")
            else:
                results.append(f"[MASK {i+1}] →\n" + "\n".join(lines))

        return "\n\n".join(results)

    except Exception as e:
        return f"Error: {str(e)}"

# Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# 🏥 Medical LM Demo")

    with gr.Row():
        with gr.Column():
            text_in = gr.Textbox(
                label="Enter text with [MASK]",
                value="symptoms of diabetes include polyuria and [MASK]",
                lines=2,
            )
            topk_in = gr.Slider(1, 10, value=5, step=1, label="Top-K")
            submit_btn = gr.Button("Submit")
            clear_btn = gr.Button("Clear")

        with gr.Column():
            output = gr.Textbox(label="Output", lines=12)

    submit_btn.click(fn=predict_masked, inputs=[text_in, topk_in], outputs=output)
    clear_btn.click(fn=lambda: "", inputs=None, outputs=output)

demo.launch()
