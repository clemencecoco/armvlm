"""Run a Qwen-VL model (base or with a LoRA adapter) on the test set and write preds.jsonl
for eval_plans.py. Needs a GPU (run on Sol).

  python vlm/predict_qwen.py --data data --model Qwen/Qwen2-VL-2B-Instruct --out preds_base.jsonl
  python vlm/predict_qwen.py --data data --model Qwen/Qwen2-VL-2B-Instruct \
         --adapter saves/qwen2vl-2b-arm-lora --out preds_lora.jsonl

Untested starting point: check against the current transformers / Qwen-VL docs if an API has changed.
"""
import argparse, json, os
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
ap.add_argument("--adapter")
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

processor = AutoProcessor.from_pretrained(a.model)
model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="auto")
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()

test = json.load(open(os.path.join(a.data, "test.json")))
if a.limit:
    test = test[:a.limit]
with open(a.out, "w") as f:
    for i, ex in enumerate(test):
        system = ex["messages"][0]["content"]
        instruction = ex["messages"][1]["content"].replace("<image>", "")
        image = Image.open(os.path.join(a.data, ex["images"][0])).convert("RGB")
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        f.write(json.dumps({"prediction": text}, ensure_ascii=False) + "\n")
        if i % 20 == 0:
            print(i, instruction, "->", text[:120], flush=True)
