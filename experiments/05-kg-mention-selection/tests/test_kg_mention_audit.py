import importlib.util
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
spec=importlib.util.spec_from_file_location("mention_audit",ROOT/"scripts/kg_mention_audit.py")
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)


def test_independent_audit_refuses_missing_and_duplicate_predictions():
    row={"patient_id":"1","method":"full_note"};expected={("1","full_note")}
    M.check_matrix([row],[row],expected)
    with pytest.raises(ValueError,match="answers"):M.check_matrix([row],[],expected)
    with pytest.raises(ValueError,match="duplicate"):M.check_matrix([row],[row,row],expected)


def test_summary_audit_accepts_roundoff_but_rejects_real_changes():
    errors=[];M.close_tree({"f1":.1+1e-15,"n":2000},{"f1":.1,"n":2000},errors)
    with pytest.raises(ValueError,match="metric"):M.close_tree({"f1":.101},{"f1":.1},[])
    with pytest.raises(ValueError,match="value"):M.close_tree({"n":1999},{"n":2000},[])
