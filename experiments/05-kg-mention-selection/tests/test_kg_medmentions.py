import gzip
import importlib.util
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("medmentions",ROOT/"scripts/kg_medmentions.py")
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)


def test_oracle_parser_validates_offsets_and_keeps_gold_cui(tmp_path):
    path=tmp_path/"test.gz"
    text="1|t|No fever.\n1|a|Aspirin stopped.\n1\t3\t8\tfever\tT184\tUMLS:C0015967\n\n"
    with gzip.open(path,"wt") as f:f.write(text)
    rows=M.parse(path,{"1"})
    assert len(rows)==1 and rows[0]["gold_cuis"]==["C0015967"]
    assert M.parse(path,{"2"})==[]
    with gzip.open(path,"wt") as f:f.write(text.replace("\t3\t8\t","\t4\t8\t"))
    with pytest.raises(ValueError,match="offsets"):M.parse(path,{"1"})
