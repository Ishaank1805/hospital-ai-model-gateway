import sys
from types import SimpleNamespace
from clinical_gateway.selection import LayaSelector

def test_cuda_device_forwarded(monkeypatch):
    seen = {}
    def load(path, device):
        seen['device'] = device
        return SimpleNamespace(cfg={'max_len':1024})
    monkeypatch.setitem(sys.modules, 'laya', SimpleNamespace(load=load))
    LayaSelector(len, model_path='checkpoint', device='cuda')
    assert seen['device'] == 'cuda'
