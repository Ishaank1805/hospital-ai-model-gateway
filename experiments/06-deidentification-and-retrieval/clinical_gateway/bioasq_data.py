"""Official BioASQ import boundary; gold is never put in inference state."""
import hashlib
import re


def pubmed_id(value):
    match = re.fullmatch(r'(?:https?://(?:www\.)?ncbi\.nlm\.nih\.gov/pubmed/|https?://pubmed\.ncbi\.nlm\.nih\.gov/)?([0-9]+)/?', str(value))
    if not match:
        raise ValueError(f'expected a PubMed ID or URL: {value}')
    return match.group(1)


def official_questions(payload):
    rows = payload.get('questions')
    if not isinstance(rows, list) or not rows:
        raise ValueError('official BioASQ JSON must contain a nonempty questions list')
    queries = []; gold = []; ids = set()
    for row in rows:
        qid, text = row.get('id'), row.get('body')
        if not isinstance(qid, str) or not qid or qid in ids or not isinstance(text, str) or not text.strip():
            raise ValueError('missing question text/ID or duplicate ID')
        ids.add(qid)
        documents = sorted({pubmed_id(d) for d in row.get('documents', [])})
        if not documents:
            raise ValueError(f'question {qid} has no article gold')
        group = hashlib.sha256(' '.join(text.casefold().split()).encode()).hexdigest()
        # Duplicate texts are kept in the same split. Their shared group is
        # explicit for later group-aware evaluation or curation.
        query = {'id': qid, 'body': text, 'question_group_sha256': group,
                 'split': 'development' if int(group[:8], 16) % 5 == 0 else 'test'}
        queries.append(query)
        gold.append({**query, 'documents': documents, 'snippets': row.get('snippets', [])})
    return queries, gold
