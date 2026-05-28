import requests
import os

os.makedirs('models/llava-v1.5-7b', exist_ok=True)

base_url = 'https://hf-mirror.com/liuhaotian/llava-v1.5-7b/resolve/main'

files = [
    ('mm_projector.bin', 41961085),
    ('pytorch_model-00001-of-00002.bin', 9976634558),
    ('pytorch_model-00002-of-00002.bin', 3542276251),
    ('pytorch_model.bin.index.json', 27402),
    ('config.json', 1203),
    ('generation_config.json', 131),
    ('special_tokens_map.json', 462),
    ('tokenizer.model', -1),
    ('tokenizer_config.json', 784),
]
for filename, expected_size in files:
    dest = f'models/llava-v1.5-7b/{filename}'
    existing = os.path.getsize(dest) if os.path.exists(dest) else 0
    
    if expected_size > 0 and existing >= expected_size:
        print(f'Skipping {filename} (already complete)')
        continue
    
    url = f'{base_url}/{filename}'
    headers = {'Range': f'bytes={existing}-'} if existing > 0 else {}
    
    print(f'Downloading {filename} (from {existing//1024//1024}MB)...')
    with requests.get(url, stream=True, verify=False, headers=headers) as r:
        r.raise_for_status()
        total = existing + int(r.headers.get('content-length', 0))
        downloaded = existing
        with open(dest, 'ab') as f:
            for chunk in r.iter_content(chunk_size=8192*1024):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100 // total
                    print(f'  {pct}% ({downloaded//1024//1024}MB / {total//1024//1024}MB)', end='\r')
    print(f'  Done: {filename}')

print('All done!')