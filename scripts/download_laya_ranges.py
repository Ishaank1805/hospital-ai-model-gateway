"""Fetch the pinned public Laya artifact using verified HTTP byte ranges.

Each response must match its requested Content-Range. Publication requires the
entire file's SHA-256 to equal the immutable Hugging Face LFS object digest.
"""
import concurrent.futures,hashlib,os,shutil,time
from pathlib import Path
import requests
from huggingface_hub import get_hf_file_metadata,hf_hub_url

REPO='convaiinnovations/laya';REVISION='7b928d828b7b0e022f929d9bd2e44165aa270148'

def download(repo=REPO,revision=REVISION,filename='model.safetensors'):
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Run through SLURM')
    meta=get_hf_file_metadata(hf_hub_url(repo,filename,revision=revision))
    expected=meta.etag
    if len(expected)!=64 or not all(c in '0123456789abcdef' for c in expected):raise ValueError('Expected immutable SHA-256 LFS digest')
    cache=Path(os.environ['HF_HOME'])/'hub'/('models--'+repo.replace('/','--'))/'blobs';cache.mkdir(parents=True,exist_ok=True)
    target=cache/expected
    if target.exists():return
    parts=Path('.cache/laya_ranges')/expected;parts.mkdir(parents=True,exist_ok=True)
    chunk=16*1024*1024;ranges=[(start,min(start+chunk,meta.size)-1) for start in range(0,meta.size,chunk)]
    def fetch(pair):
        start,end=pair;path=parts/f'{start}.part'
        if path.exists() and path.stat().st_size==end-start+1:return end-start+1
        for attempt in range(4):
            tmp=path.with_suffix('.tmp')
            try:
                with requests.get(meta.location,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,60)) as response:
                    if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{meta.size}':
                        raise ValueError('Server did not honor exact byte range')
                    with tmp.open('wb') as output:
                        for block in response.iter_content(1024*1024):output.write(block)
                if tmp.stat().st_size!=end-start+1:raise ValueError('Incomplete range transfer')
                tmp.replace(path);return end-start+1
            except (requests.RequestException,ValueError):
                tmp.unlink(missing_ok=True)
                if attempt==3:raise RuntimeError(f'Range transfer failed at byte {start}') from None
                time.sleep(2**attempt)
    received=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for future in concurrent.futures.as_completed([pool.submit(fetch,pair) for pair in ranges]):
            received+=future.result();print(f'verified ranges {received}/{meta.size} bytes',flush=True)
    assembled=target.with_suffix('.verified-download');digest=hashlib.sha256()
    with assembled.open('wb') as output:
        for start,end in ranges:
            with (parts/f'{start}.part').open('rb') as source:
                while block:=source.read(1024*1024):digest.update(block);output.write(block)
    if assembled.stat().st_size!=meta.size or digest.hexdigest()!=expected:
        assembled.unlink(missing_ok=True);shutil.rmtree(parts)
        raise ValueError('Pinned model SHA-256 verification failed')
    assembled.replace(target);shutil.rmtree(parts)
    print('Pinned artifact SHA-256 verified:',filename,expected,flush=True)
def main():download()
if __name__=='__main__':main()
