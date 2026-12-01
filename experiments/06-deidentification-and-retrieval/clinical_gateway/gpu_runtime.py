"""GPU experiment admission; CPU thermal policy is not applied to cluster GPUs."""
import os

class GPUExecutionGuard:
    def __init__(self):
        import torch
        if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU experiments require a SLURM allocation')
        if not torch.cuda.is_available():raise RuntimeError('SLURM job has no usable CUDA GPU')
    def before_step(self): pass
    def stats(self):
        import torch
        return {'device':'cuda','gpu':torch.cuda.get_device_name(),'slurm_job_id':os.environ['SLURM_JOB_ID'],
                'max_memory_allocated':torch.cuda.max_memory_allocated()}
