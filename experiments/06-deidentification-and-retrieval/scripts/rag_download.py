"""Fetch pinned RAG inputs into rag/: MedRAG Textbooks + StatPearls chunks, MedQA, BioASQ, MIRAGE, Qwen2.5-3B and Laya."""
import hashlib,importlib.util,json,shutil,socket,tarfile,urllib.request
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT=Path('rag')
MEDRAG='7599a728a28789fd601728c08d313b1148051f41'
MIRAGE='392943af99cd94cafd50a0de2e7fca24bbf65494'
STATPEARLS='https://ftp.ncbi.nlm.nih.gov/pub/litarch/3d/12/statpearls_NBK430685.tar.gz'
HF=[ # repo, type, revision, local dir, files
    ('MedRAG/textbooks','dataset','9c72838920a1323ffa867467d3f7aa7b36b0f994','corpus/textbooks',['chunk/*']),
    ('GBaker/MedQA-USMLE-4-options','dataset','0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18','datasets/medqa',['phrases_no_exclude_*.jsonl']),
    ('jmhb/BioASQ','dataset','8eb56db5f3f43ce7c4102169b24158ad2dc53a74','datasets/bioasq',['data/yesno-*','data/factoid-*']),
    ('Qwen/Qwen2.5-3B-Instruct','model','aa8e72537993ba99e69dfaafa59ed015b17504d1','models/qwen',None),
    ('ncbi/MedCPT-Cross-Encoder','model','71caf65d4927987813984f54c284405a13fcca49','models/medcpt_ce',None),  # baseline reranker
    ('convaiinnovations/laya','model','7b928d828b7b0e022f929d9bd2e44165aa270148','models/laya',None),  # anivarth's base checkpoint
]

socket.setdefaulttimeout(60)  # urlretrieve has no timeout; a stalled connection otherwise hangs forever

def fetch(url,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        part=dest.with_name(dest.name+'.part');urllib.request.urlretrieve(url,part);part.rename(dest)
    return dest

def sha256(path):
    digest=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):digest.update(block)
    return digest.hexdigest()

def statpearls(manifest):
    """Chunk StatPearls with MedRAG's own extractor; the NCBI tarball is updated over time, so record its hash."""
    base=ROOT/'corpus/statpearls';out=base/'chunk'
    if out.exists():return
    spec=importlib.util.spec_from_file_location('medrag_statpearls',ROOT/'third_party/medrag_statpearls.py')
    medrag=importlib.util.module_from_spec(spec);spec.loader.exec_module(medrag)
    tar=fetch(STATPEARLS,base/'statpearls.tar.gz');manifest['statpearls_tar_sha256']=sha256(tar)
    with tarfile.open(tar) as t:t.extractall(base,filter='data')
    tmp=base/'chunk.part';tmp.mkdir(exist_ok=True);failed=[]
    for path in sorted((base/'statpearls_NBK430685').glob('*.nxml')):
        try:rows=medrag.extract(str(path))
        except Exception:failed.append(path.name);continue
        if rows:(tmp/f'{path.stem}.jsonl').write_text('\n'.join(rows))
    tmp.rename(out);manifest['statpearls_unparsed_files']=failed
    shutil.rmtree(base/'statpearls_NBK430685');tar.unlink()  # raw XML is not needed after chunking; frees shared disk

def main():
    manifest={'medrag_commit':MEDRAG,'mirage_commit':MIRAGE,'hf':{}}
    for name in ('statpearls','template'):
        fetch(f'https://raw.githubusercontent.com/Teddy-XiongGZ/MedRAG/{MEDRAG}/src/{"data/" if name=="statpearls" else ""}{name}.py',
              ROOT/f'third_party/medrag_{name}.py')
    mirage=fetch(f'https://raw.githubusercontent.com/Teddy-XiongGZ/MIRAGE/{MIRAGE}/benchmark.json',ROOT/'datasets/mirage/benchmark.json')
    manifest['mirage_sha256']=sha256(mirage)
    for repo,kind,revision,local,files in HF:
        snapshot_download(repo,repo_type=kind,revision=revision,local_dir=ROOT/local,allow_patterns=files)
        manifest['hf'][repo]=revision
    statpearls(manifest)
    for corpus in ('textbooks','statpearls'):
        files=sorted((ROOT/'corpus'/corpus/'chunk').glob('*.jsonl'))
        manifest[f'{corpus}_snippets']=sum(1 for f in files for line in open(f) if line.strip())
    old=json.loads((ROOT/'manifest.json').read_text()) if (ROOT/'manifest.json').exists() else {}
    (ROOT/'manifest.json').write_text(json.dumps({**old,**manifest},indent=2))
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
