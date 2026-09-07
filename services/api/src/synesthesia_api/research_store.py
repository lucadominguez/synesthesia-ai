"""Browser-private SQLite research state. Clock injection exists only in Python tests."""
from __future__ import annotations
import json
import math
import re
import secrets
import sqlite3
import time
from pathlib import Path
from threading import RLock

CONDITIONS = ('plain', 'continuous', 'spatial', 'stable')


class ResearchStore:
    def __init__(self, path: Path, clock=time.time):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        path.chmod(0o600)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS records(owner TEXT, id TEXT, kind TEXT, body TEXT, PRIMARY KEY(owner,id))')
        self.db.commit()
        self.lock = RLock()
        self.clock = clock

    def put(self, owner, key, kind, body):
        with self.lock, self.db:
            self.db.execute('INSERT OR REPLACE INTO records VALUES(?,?,?,?)', (owner, key, kind, json.dumps(body, allow_nan=False)))
        return body

    def get(self, owner, key):
        with self.lock:
            row = self.db.execute('SELECT body FROM records WHERE owner=? AND id=?', (owner, key)).fetchone()
        if row is None:
            raise KeyError('Record not found in this browser profile.')
        return json.loads(row[0])

    def all(self, owner, kind):
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute('SELECT body FROM records WHERE owner=? AND kind=? ORDER BY rowid', (owner, kind))]

    def new_owner(self):
        owner = secrets.token_hex(32)
        self.put(owner, 'profile', 'profile', {'trained': False, 'overrides': {}})
        return owner

    def add_book(self, owner, book):
        with self.lock:
            existing = next((b for b in self.all(owner, 'book') if b['source_sha256'] == book['source_sha256']), None)
            if existing:
                return existing
            book = dict(book, id=secrets.token_hex(16), seen=False, added_at=self.clock())
            return self.put(owner, book['id'], 'book', book)

    def enroll(self, owner, book_id, track, days):
        with self.lock:
            book = self.get(owner, book_id)
            profile = self.get(owner, 'profile')
            if track not in ('strict', 'trained', 'assisted') or days not in (1, 7, 30):
                raise ValueError('Choose strict, trained or assisted and 1, 7 or 30 days.')
            if book['seen'] or any(s['book_id'] == book_id for s in self.all(owner, 'study')):
                raise ValueError('This source was already opened or enrolled. Use unfamiliar material for a first-exposure study.')
            if track == 'trained' and not profile['trained']:
                raise ValueError('Complete the reusable-code exercise before the trained track.')
            if track == 'strict' and profile['trained']:
                raise ValueError('This profile has prior code training. Choose trained or assisted, not untrained strict.')
            passages = [p for p in book['passages'] if p['words'] > 0]
            if len(passages) < 4:
                raise ValueError('A comparison needs at least four passages. Import a longer unfamiliar chapter.')
            trials = []
            for offset in range(0, len(passages), 4):
                block = list(CONDITIONS)
                secrets.SystemRandom().shuffle(block)
                for p, condition in zip(passages[offset:offset + 4], block):
                    source = book['text'][p['start']:p['end']]
                    candidates = list(re.finditer(r'\b(?:\d+(?:\.\d+)?|[A-Za-z]{5,})\b', source))
                    if not candidates:
                        raise ValueError('Each English study passage needs an assessable number or word.')
                    target = next((m for m in candidates if m.group()[0].isdigit()), max(candidates, key=lambda m: len(m.group())))
                    trials.append({'index': len(trials), 'passage': p['index'], 'condition': condition,
                                   'propensity': .25, 'seconds_required': max(10, math.ceil(p['words'] / 3)),
                                   'active_seconds': 0, 'question': source[:target.start()] + '____' + source[target.end():],
                                   'expected': target.group(), 'target_start': p['start'] + target.start(), 'target_end': p['start'] + target.end()})
            study = {'id': secrets.token_hex(16), 'book_id': book_id, 'book_hash': book['source_sha256'],
                     'title': book['title'], 'track': track, 'days': days, 'index': 0, 'status': 'reading',
                     'created_at': self.clock(), 'trials': trials, 'cue_overrides': profile['overrides'].copy(),
                     'protocol': 'matched-180wpm-block-randomized-1', 'sound': False, 'motion': False,
                     'limitations': 'Exploratory within-book comparison. One delayed test per source. Client-reported visibility, external rereading not observable. Cloze samples are not comprehensive whole-book coverage.'}
            return self.put(owner, study['id'], 'study', study)

    def _current(self, owner, key):
        study = self.get(owner, key)
        if study['status'] != 'reading':
            raise ValueError('Study is not reading.')
        return study, study['trials'][study['index']]

    def prepare(self, owner, key, payload):
        with self.lock:
            s, t = self._current(owner, key)
            if 'started_at' in t:
                raise ValueError('This exposure already started.')
            t['prepared'] = payload
            self.put(owner, key, 'study', s)

    def start(self, owner, key):
        with self.lock:
            s, t = self._current(owner, key)
            if 'prepared' not in t:
                raise ValueError('Prepare this passage first.')
            if t['active_seconds'] >= t['seconds_required']:
                raise ValueError('Exposure budget consumed. Finish this passage without revealing it again.')
            if 'started_at' not in t:
                t.update(started_at=self.clock(), heartbeat=self.clock(), visible=False, resumes=0)
                self.put(owner, key, 'study', s)
            else:
                t['resumes'] = t.get('resumes', 0) + 1
                self.put(owner, key, 'study', s)
            return s

    def tick(self, owner, key, visible):
        with self.lock:
            s, t = self._current(owner, key)
            if 'started_at' not in t:
                raise ValueError('Exposure has not started.')
            now = self.clock()
            gap = now - t['heartbeat']
            if visible and t['visible'] and 0 <= gap <= 6:
                t['active_seconds'] = min(t['seconds_required'], t['active_seconds'] + gap)
            t.update(heartbeat=now, visible=bool(visible))
            self.put(owner, key, 'study', s)
            return {'active_seconds': t['active_seconds'], 'seconds_required': t['seconds_required']}

    def finish(self, owner, key):
        with self.lock:
            s, t = self._current(owner, key)
            if t['active_seconds'] < t['seconds_required']:
                raise ValueError('Keep the passage visible for its matched reading interval.')
            t['finished_at'] = self.clock()
            # Retain reproducible lineage/features, not every rendered glyph forever.
            for name in ('semantic', 'neural'):
                original = t['prepared'][name]
                t['prepared'][name] = {k: original[k] for k in ('source_sha256', 'policy_version', 'model', 'features', 'research_features') if k in original}
            s['index'] += 1
            if s['index'] == len(s['trials']):
                s.update(status='waiting', completed_reading_at=self.clock(), due_at=self.clock() + s['days'] * 86400)
            return self.put(owner, key, 'study', s)

    def _due(self, owner, key):
        s = self.get(owner, key)
        if s['status'] not in ('waiting', 'answering') or self.clock() < s.get('due_at', float('inf')):
            raise ValueError('Delayed assessment is not due or has already finished.')
        return s

    def recall(self, owner, key, text, comprehension, application):
        with self.lock:
            s = self._due(owner, key)
            if 'free_recall' in s:
                raise ValueError('Unaided responses are already locked.')
            s.update(free_recall=text, comprehension=comprehension, application=application,
                     recall_at=self.clock(), status='answering')
            return self.put(owner, key, 'study', s)

    def questions(self, owner, key):
        s = self._due(owner, key)
        if 'free_recall' not in s:
            raise ValueError('Submit unaided recall before seeing any source cues.')
        return [{'index': t['index'], 'prompt': t['question']} for t in s['trials'] if 'answer' not in t]

    def answer(self, owner, key, index, answer, confidence):
        with self.lock:
            s = self._due(owner, key)
            if 'free_recall' not in s or not 0 <= index < len(s['trials']):
                raise ValueError('Invalid assessment step.')
            t = s['trials'][index]
            if 'answer' in t:
                raise ValueError('Answer is locked.')
            t.update(answer=answer, confidence=confidence, score=int(answer.strip().casefold() == t['expected'].casefold()), answered_at=self.clock())
            if all('answer' in trial for trial in s['trials']):
                s.update(status='complete', assessed_at=self.clock())
            return self.put(owner, key, 'study', s)

    def export(self, owner):
        return {'schema': 'memory-research-1', 'profile': self.get(owner, 'profile'),
                'books': self.all(owner, 'book'), 'studies': self.all(owner, 'study'), 'fits': self.all(owner, 'fit')}

    def delete_book(self, owner, key):
        with self.lock, self.db:
            self.get(owner, key)
            keys = [key] + [s['id'] for s in self.all(owner, 'study') if s['book_id'] == key]
            self.db.executemany('DELETE FROM records WHERE owner=? AND id=?', [(owner, k) for k in keys])
            self.db.execute("DELETE FROM records WHERE owner=? AND kind='fit'", (owner,))
