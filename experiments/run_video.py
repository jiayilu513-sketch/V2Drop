import cv2
import json
import time
import torch
import numpy as np
from PIL import Image
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path, tokenizer_image_token
from llava.constants import IMAGE_TOKEN_INDEX

# 截取视频帧
video_path = 'data/testvedio01.mp4'
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
frames = []
frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_idx % int(fps) == 0:  # 每秒取1帧
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(Image.fromarray(frame_rgb).resize((336, 336)))
    frame_idx += 1
cap.release()
print(f'共截取 {len(frames)} 帧')

# 加载模型
model_path = 'models/llava-v1.5-7b'
model_name = get_model_name_from_path(model_path)
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path, None, model_name, load_4bit=True
)

# 用英文问题测试
questions_cn = [
    'What is in this image?',
    'What is the person doing?',
    'What is the main color in this image?',
    'Is this indoors or outdoors?',
    'How many people are in this image?',
]

results = {}

for drop_ratio in [0.0, 0.25, 0.5, 0.75]:
    print(f'\n=== drop_ratio: {drop_ratio} ===')
    total_time = 0
    count = 0

    for i, frame in enumerate(frames[:5]):
        image_tensor = image_processor.preprocess(frame, return_tensors='pt')['pixel_values'].half().cuda()
        question = questions_cn[i % len(questions_cn)]
        prompt = f"USER: <image>\n{question} ASSISTANT:"
        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

        model.model.prev_hidden_states = None
        model.model.image_token_amount_after_selection = 0

        start = time.time()
        with torch.inference_mode():
            output_ids = model.generate(input_ids, images=image_tensor, max_new_tokens=20, use_cache=True)
        elapsed = time.time() - start

        answer = tokenizer.decode(output_ids[0, input_ids.shape[1]:], skip_special_tokens=True)
        print(f'  帧{i+1} | 问:{question} | 答:{answer[:30]} | {elapsed:.2f}s')
        total_time += elapsed
        count += 1

    avg_time = total_time / count if count > 0 else 0
    results[drop_ratio] = avg_time
    print(f'  平均: {avg_time:.2f}s/帧')

print('\n=== 汇总 ===')
baseline = results[0.0]
for ratio, t in results.items():
    speedup = baseline / t
    print(f'drop {ratio:.0%}: {t:.2f}s, speedup {speedup:.2f}x')