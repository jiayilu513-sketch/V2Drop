import json
import time
import torch
import numpy as np
from PIL import Image
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX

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

image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda()

results = {}

for drop_ratio in [0.0, 0.25, 0.5, 0.75]:
    print(f'\n=== drop_ratio: {drop_ratio} ===')
    total_time = 0
    for i in range(20):
        question = questions[i]['question']
        prompt = f"USER: <image>\n{question} Answer in one word. ASSISTANT:"
        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        model.model.prev_hidden_states = None
        model.model.image_token_amount_after_selection = 0
        start = time.time()
        with torch.inference_mode():
            output_ids = model.generate(input_ids, images=image_tensor, max_new_tokens=10, use_cache=True)
        elapsed = time.time() - start
        total_time += elapsed
    avg_time = total_time / 20
    results[drop_ratio] = avg_time
    print(f'avg time: {avg_time:.2f}s')

print('\n=== 汇总 ===')
baseline = results[0.0]
for ratio, t in results.items():
    speedup = baseline / t
    print(f'drop {ratio:.0%}: {t:.2f}s, speedup {speedup:.2f}x')