"""Stage the pinned Qwen QA weights using the verified range downloader."""
import json,os
from huggingface_hub import hf_hub_download,snapshot_download
from download_laya_ranges import download
MODEL='Qwen/Qwen2.5-3B-Instruct';REVISION='aa8e72537993ba99e69dfaafa59ed015b17504d1'
if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Run through SLURM')
index=hf_hub_download(MODEL,'model.safetensors.index.json',revision=REVISION)
shards=sorted(set(json.load(open(index))['weight_map'].values()))
for shard in shards:
 print('Downloading pinned shard:',shard,flush=True)
 download(MODEL,REVISION,shard)
path=snapshot_download(MODEL,revision=REVISION,allow_patterns=['*.json','*.safetensors','merges.txt','vocab.json'])
print('Verified QA checkpoint ready:',path,flush=True)
