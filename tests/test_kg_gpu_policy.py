import os
from pathlib import Path
import subprocess

import pytest

GUARD=Path(__file__).resolve().parents[1]/"scripts/kg_require_2080.sh"


@pytest.mark.parametrize("name,allowed",[("NVIDIA GeForce RTX 2080 Ti",True),
                                       ("NVIDIA GeForce GTX 1080 Ti",False),
                                       ("NVIDIA GeForce RTX 4090",False),
                                       ("NVIDIA A100",False)])
def test_gpu_policy_before_model_loading(tmp_path,name,allowed):
    fake=tmp_path/"nvidia-smi"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$TEST_GPU_NAME"\n')
    fake.chmod(0o755)
    env={**os.environ,"SLURM_JOB_ID":"test","PATH":str(tmp_path)+":"+os.environ["PATH"],"TEST_GPU_NAME":name}
    result=subprocess.run(["bash",str(GUARD)],env=env,capture_output=True,text=True)
    assert (result.returncode==0)==allowed


def test_no_allocation_does_not_probe_the_laptop_gpu(tmp_path):
    fake=tmp_path/"nvidia-smi";marker=tmp_path/"called"
    fake.write_text('#!/bin/sh\ntouch "$TEST_MARKER"\n');fake.chmod(0o755)
    env={**os.environ,"PATH":str(tmp_path)+":"+os.environ["PATH"],"TEST_MARKER":str(marker)}
    env.pop("SLURM_JOB_ID",None)
    result=subprocess.run(["bash",str(GUARD)],env=env,capture_output=True,text=True)
    assert result.returncode!=0 and not marker.exists()
