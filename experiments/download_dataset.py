import requests
import os
import json

os.makedirs('datasets/activitynet-qa', exist_ok=True)

base_url = 'https://raw.githubusercontent.com/MILVLG/activitynet-qa/master/dataset'
files = [
    'train_q.json',
    'train_a.json', 
    'val_q.json',
    'val_a.json',
    'test_q.json',
    'test_a.json',
]

for filename in files:
    url = f'{base_url}/{filename}'
    dest = f'datasets/activitynet-qa/{filename}'
    print(f'Downloading {filename}...')
    with requests.get(url, stream=True, verify=False) as r:
        r.raise_for_status()
        with open(dest, 'wb') as f:
            f.write(r.content)
    print(f'  Done: {filename}')

print('All done!')
