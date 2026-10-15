"""Atomic, identity-checked progress. A finished run with errors is incomplete."""
import json
from pathlib import Path
from .reporting import write_report

class RunState:
    def __init__(self,path,identity,requested):
        self.path=Path(path); self.identity=identity
        self.requested=[str(x) for x in requested]
        if len(set(self.requested))!=len(self.requested): raise ValueError('duplicate requested IDs')
        self.results={}; self.errors={}; self.attempt_errors={}
        if self.path.exists():
            old=json.loads(self.path.read_text())
            if old['identity']!=identity or old['requested_ids']!=self.requested:
                raise ValueError('resume identity mismatch')
            self.results=old['results']; self.errors=old['errors']
            self.attempt_errors=old.get('attempt_errors',{})
    def retry_errors(self):
        for key,error in self.errors.items():
            self.attempt_errors.setdefault(key,[]).append(error)
        self.errors={}
        write_report(self.path,self.payload())
    def done(self,key): return str(key) in self.results or str(key) in self.errors
    def record(self,key,result=None,error=None):
        key=str(key)
        if key not in self.requested: raise ValueError('unknown requested ID')
        if self.done(key): raise ValueError('duplicate result')
        if error is None: self.results[key]=result
        else: self.errors[key]=str(error)
        write_report(self.path,self.payload())
    def payload(self):
        finished=len(self.results)+len(self.errors)==len(self.requested)
        return {'identity':self.identity,'requested_ids':self.requested,'requested':len(self.requested),
            'results':self.results,'errors':self.errors,'succeeded':len(self.results),'failed':len(self.errors),
            'attempt_errors':self.attempt_errors,'finished':finished,'complete':finished and not self.errors}
