import torch
from fastapi import FastAPI, Body
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForTokenClassification
from huggingface_hub import snapshot_download
import string
app = FastAPI()

# Download full model + tokenizer files locally
MODEL_NAME = "microsoft/deberta-v3-large"
LOCAL_MODEL_PATH = snapshot_download(MODEL_NAME)

# Load slow tokenizer explicitly
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH, use_fast=False)

# Load model
model = AutoModelForTokenClassification.from_pretrained(LOCAL_MODEL_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

id2label = model.config.id2label
AI_LABELS = {"AI", "I-AI", "B-AI"}
CONFIDENCE_THRESHOLD = 0.9

@app.post("/detect_ai_from_text")
async def detect_ai_tokens(texts: List[str] = Body(..., embed=True)):
    all_results = []

    punctuation_set = set(string.punctuation)  # common punctuation symbols

    for text in texts:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            return_offsets_mapping=True,
            return_attention_mask=True,
            return_token_type_ids=False
        )

        offset_mapping = inputs.pop("offset_mapping")[0]  # batch size is 1
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits  # (1, seq_len, num_labels)
            probs = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(probs, dim=-1).squeeze(0).tolist()
            tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"].squeeze(0))
            punctuation_set = set(string.punctuation)
            
            print(f"tokenization result======>{tokens}, {predictions}, {offset_mapping}")
            
            filtered_labels = []
            for token, pred, offset in zip(tokens, predictions, offset_mapping):
                # Remove punctuation tokens completely, including common tokens like "##."
                # tokenizer may add "##" or other subword tokens, so check token after stripping "##"

                filtered_labels.append(int(pred))

        all_results.append(filtered_labels)

    return all_results


if __name__ == "__main__":
    import uvicorn
    # uvicorn.run(app, host="0.0.0.0", port=8099, reload=True)
