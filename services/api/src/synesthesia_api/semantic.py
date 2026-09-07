"""Pinned local sentence embeddings + versioned experimental semantic cue grammar."""
from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from synesthesia_worker.tribe.alignment import _source_tokens
from .research_content import source_hash

REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
POLICY = 'stable-semantic-families-1'
FILES = {'model_quint8_avx2.onnx': 'b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21',
         'tokenizer.json': 'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037'}
FAMILY_NAMES = ('matter', 'life', 'people', 'place', 'time', 'quantity', 'thought', 'action')
ANCHORS = (
    'Physical matter, energy, forces, chemistry, material, light, heat and objects.',
    'Living organisms, biology, plants, animals, bodies, growth and health.',
    'People, society, family, friendship, cooperation, conflict and institutions.',
    'Places, location, space, geography, cities, landscapes and distance.',
    'Time, history, duration, before, after, sequence, past and future.',
    'Quantity, number, amount, mathematics, measurement, proportion and probability.',
    'Thinking, knowledge, memory, perception, ideas, belief, emotion and reasoning.',
    'Action, movement, change, doing, building, transformation and mechanisms.',
)
STOP = set('a an the and or of in on at to by for with from is are was were be been it its this that these those as if then than'.split())


class LocalMiniLM:
    def __init__(self, root: Path | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        root = root or Path(os.environ.get('SYNESTHESIA_SEMANTIC_MODEL', 'models/cache/semantic-minilm'))
        for name, expected in FILES.items():
            path = root / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError('Pinned semantic model missing or checksum mismatch. Run scripts/install-semantic-model.py.')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(root / 'model_quint8_avx2.onnx'), options, providers=['CPUExecutionProvider'])
        self.tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token='[PAD]')
        self.lock = Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        outputs = []
        with self.lock:
            for offset in range(0, len(texts), 16):
                tokens = self.tokenizer.encode_batch(texts[offset:offset + 16])
                ids = np.array([t.ids for t in tokens], dtype=np.int64)
                mask = np.array([t.attention_mask for t in tokens], dtype=np.int64)
                feed = {'input_ids': ids, 'attention_mask': mask, 'token_type_ids': np.zeros_like(ids)}
                values = self.session.run(None, {i.name: feed[i.name] for i in self.session.get_inputs()})[0]
                pooled = (values * mask[:, :, None]).sum(1) / np.maximum(mask.sum(1)[:, None], 1)
                outputs.append(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
        return np.concatenate(outputs)


class SemanticEncoder:
    def __init__(self, backend=None):
        self.backend = backend or LocalMiniLM()
        self.anchors = self.backend.encode(list(ANCHORS))

    @lru_cache(maxsize=512)
    def _encode(self, text: str):
        return self.backend.encode([text])[0]

    def analyze(self, source: str, overrides: dict | None = None) -> dict:
        if not source.strip() or len(source) > 2000 or len(_source_tokens(source)) > 120:
            raise ValueError('Semantic passages require 1-120 words, at most 2000 codepoints.')
        tokens = _source_tokens(source)
        words = []
        histogram = np.zeros(8)
        # Context resolves coarse senses. The same term+sense keeps its ID and treatment.
        sentences = list(re.finditer(r'[^.!?\n]+[.!?\n]*', source))
        for token in tokens:
            term = token.text.casefold()
            context = next((s.group() for s in sentences if s.start() <= token.start < s.end()), source)
            term_vector = self._encode(term)
            vector = .85 * term_vector + .15 * self._encode(context)
            scores = self.anchors @ vector
            family = FAMILY_NAMES[int(np.argmax(scores))]
            concept = hashlib.sha256((POLICY + ':' + term + ':' + family).encode()).hexdigest()[:24]
            if overrides and overrides.get(concept) in FAMILY_NAMES:
                family = overrides[concept]
            active = term not in STOP
            if active:
                histogram[FAMILY_NAMES.index(family)] += 1
            words.append({'start': token.start, 'end': token.end, 'text': token.text,
                          'concept_id': concept, 'family': family, 'active': active,
                          'morphology': np.tanh(term_vector[:3] * 8).tolist(),
                          'similarity': round(float(np.max(scores)), 5)})
        histogram /= max(float(histogram.sum()), 1)
        return {'source_sha256': source_hash(source), 'policy_version': POLICY,
                'features': histogram.tolist(), 'words': words,
                'model': {'name': 'sentence-transformers/all-MiniLM-L6-v2', 'revision': REVISION,
                          'license': 'Apache-2.0', 'retention_trained': False},
                'limitations': 'English coarse semantic families, not validated senses or optimal memory cues. Similarity is not calibrated confidence. Grammar is designed, not decoded from brain data.'}
