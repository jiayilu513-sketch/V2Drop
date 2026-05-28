import json
import time
import torch
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX
from PIL import Image

import numpy as np
arr = np.random.randint(0, 255, (336, 336, 3), dtype=np.uint8)
arr[100:200, 100:200] = [255, 0, 0]
arr[50:150, 150:250] = [0, 255, 0]
image = Image.fromarray(arr)

model_path = 'models/llava-v1.5-7b'
model_name = get_model_name_from_path(model_path)
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path, None, model_name, load_4bit=True
)

with open('datasets/activitynet-qa/val_q.json', 'r') as f:
    questions = json.load(f)
with open('datasets/activitynet-qa/val_a.json', 'r') as f:
    answers = json.load(f)

image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda()

correct = 0
total = 0
total_time = 0

for i in range(20):
    question = questions[i]['question']
    gt_answer = answers[i]['answer'].lower().strip()

    prompt = f"USER: <image>\n{question} Answer in one word. ASSISTANT:"
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

    start = time.time()
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            max_new_tokens=10,
            use_cache=True,
        )
    elapsed = time.time() - start

    pred = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True).lower().strip()
    is_correct = gt_answer in pred or pred in gt_answer
    if is_correct:
        correct += 1
    total += 1
    total_time += elapsed

    print(f'[{i+1}/20] Q: {question[:40]} | GT: {gt_answer} | Pred: {pred} | {elapsed:.2f}s')

print(f'\n=== Baseline结果 ===')
print(f'准确率: {correct}/{total} = {correct/total*100:.1f}%')
print(f'平均推理时间: {total_time/total:.2f}s/题')