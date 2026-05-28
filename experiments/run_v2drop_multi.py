import json
import time
import torch
import numpy as np
from PIL import Image, ImageDraw
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX

def make_image(idx):
    arr = np.zeros((336, 336, 3), dtype=np.uint8)
    colors = [
        ([255,0,0],[0,255,0]),
        ([0,0,255],[255,255,0]),
        ([255,128,0],[0,128,255]),
        ([128,0,255],[0,255,128]),
        ([255,0,128],[128,255,0]),
        ([64,64,64],[192,192,192]),
        ([255,200,200],[200,255,200]),
        ([100,150,200],[200,150,100]),
        ([0,100,0],[100,0,100]),
        ([50,50,200],[200,50,50]),
    ]
    c1, c2 = colors[idx % len(colors)]
    arr[0:168, 0:168] = c1
    arr[168:336, 168:336] = c2
    arr[80:160, 160:240] = [255,255,255]
    return Image.fromarray(arr)

model_path = 'models/llava-v1.5-7b'
model_name = get_model_name_from_path(model_path)
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path, None, model_name, load_4bit=True
)

with open('datasets/activitynet-qa/val_q.json', 'r') as f:
    questions = json.load(f)

results = {}

for drop_ratio in [0.0, 0.25, 0.5, 0.75]:
    print(f'\n=== drop_ratio: {drop_ratio} ===')
    total_time = 0
    num_samples = 20

    for i in range(num_samples):
        image = make_image(i)
        image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda()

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

        print(f'  [{i+1}/{num_samples}] {elapsed:.2f}s', end='\r')

    avg_time = total_time / num_samples
    results[drop_ratio] = avg_time
    print(f'  avg: {avg_time:.2f}s/题')

print('\n=== 汇总 ===')
baseline = results[0.0]
for ratio, t in results.items():
    speedup = baseline / t
    print(f'drop {ratio:.0%}: {t:.2f}s, speedup {speedup:.2f}x')