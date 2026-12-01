"""Create the ranked view used in the consultation pilot."""
import re


def local_context(case, cap=6500):
    question = case["question"]
    terms = set(re.findall(r"\w+", question.lower()))
    notes = case["documents"].split("\n\n-------------- NEW DOCUMENT --------------\n\n")
    ranked = sorted(notes, key=lambda n: len(terms & set(re.findall(r"\w+", n.lower()))), reverse=True)
    chart = "\n\n".join(ranked)[:cap]
    return f"Question: {question}\n{case['options']}\nLocal chart excerpt:\n{chart}"

