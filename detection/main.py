import torch
from fastapi import FastAPI, Body
from transformers import AutoTokenizer, AutoModelForTokenClassification
from typing import List
import uvicorn

app = FastAPI()

#=-- model_name = "peterldasd/robert_sn32"
model_name = "models/fine-tuning/result/silver-token-ai-detection-finetune2.1/checkpoint-50000"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

@app.post("/detect_ai_from_text")
async def detect_ai_tokens(texts: List[str] = Body(..., embed=True)):
    all_results = []

    for text in texts:
        words = text.split()
        print(f"Server side texts len={len(words)}")

        # Tokenize manually split words, keep BatchEncoding object to access word_ids
        encoding = tokenizer(
            words,
            is_split_into_words=True,
            return_tensors="pt",
            truncation=True,
            max_length=len(words),
            return_attention_mask=True,
            return_token_type_ids=False
        )

        # Extract word_ids from the encoding BEFORE converting to tensors/dict
        word_ids = encoding.word_ids()

        # Move tensors to device
        inputs = {k: v.to(device) for k, v in encoding.items() if k != "word_ids"}

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1).squeeze(0).tolist()

        print(f"Server side prd len : {len(predictions)}")

        word_labels = []
        last_word_idx = None
        all_AI = True
        for idx, word_idx in enumerate(word_ids):
            # if word_idx is None:
            #     print(f"Server result {idx} {word_idx} {predictions[idx]}")
            #     continue
            # if word_idx != last_word_idx:
            label = predictions[idx]
            if label > 1:
                label = 1
            if label == 0:
                all_AI = False
            word_labels.append(label)
                # last_word_idx = word_idx
        
        if all_AI:
            word_labels[len(word_labels) - 1] = 0  # Last word should not be AI
                
        print(f"Server label length= {len(word_labels)}")       
        
        all_results.append(word_labels)

    return all_results

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8099, reload=True)
