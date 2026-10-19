"""Fine-tune Laya on the usefulness cases with anivarth's Laya-Finetune RLCD script (scripts/train_laya_medical.py).

A wrapper so the job starts as a bare `python main.py` on the shared GPU host: the arguments are set here, not on
the command line.
"""
import sys
from pathlib import Path
from clinical_gateway.rag import require_idle_gpu

def main():
    require_idle_gpu()
    sys.path.insert(0,str(Path(__file__).resolve().parent/'src/scripts'))
    import train_laya_medical
    sys.argv=['train','--task','src/tasks/rag_usefulness.yaml','--train','rag/laya/train.jsonl','--validation','rag/laya/validation.jsonl',
              '--calibration','rag/laya/calibration.jsonl','--base-path','rag/models/laya','--output','rag/checkpoints/laya_rag_usefulness']
    train_laya_medical.main()
if __name__=='__main__':main()
