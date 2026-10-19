"""One writer, one identity, durable per-query results without quadratic rewrites."""
import json
import sqlite3
from pathlib import Path


class QueryStore:
    def __init__(self, path, identity, requested):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        self.connection.execute('CREATE TABLE IF NOT EXISTS results (qid TEXT PRIMARY KEY, payload TEXT, error TEXT)')
        self.requested = [str(q) for q in requested]
        if len(set(self.requested)) != len(self.requested):
            raise ValueError('duplicate requested question')
        expected = json.dumps({'identity': identity, 'requested': self.requested}, sort_keys=True)
        old = self.connection.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
        if old and old[0] != expected:
            raise ValueError('resume identity mismatch')
        self.connection.execute("INSERT OR IGNORE INTO metadata VALUES ('identity', ?)", (expected,))
        self.connection.commit()

    def read(self, qid):
        row = self.connection.execute('SELECT payload FROM results WHERE qid=? AND error IS NULL', (str(qid),)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, qid, payload=None, error=None):
        if str(qid) not in self.requested:
            raise ValueError('unknown question')
        if self.read(qid) is not None:
            raise ValueError('successful result already exists')
        with self.connection:
            self.connection.execute('INSERT OR REPLACE INTO results VALUES (?, ?, ?)',
                (str(qid), json.dumps(payload, allow_nan=False) if error is None else None, str(error) if error is not None else None))

    def failures(self):
        return dict(self.connection.execute('SELECT qid, error FROM results WHERE error IS NOT NULL'))
