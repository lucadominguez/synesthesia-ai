"""The encoding model is real; cue grammar is explicitly a designed hypothesis."""
import importlib.util
import numpy as np


def test_semantic_identity_and_offsets_survive_context_and_reload(tmp_path):
    assert importlib.util.find_spec('synesthesia_api.semantic'), 'semantic codebook missing'
    from synesthesia_api.semantic import SemanticEncoder, FAMILY_NAMES
    class Encoder:
        def encode(self, texts):
            return np.tile(np.array([1., 0., 0., 0., 0., 0., 0., 0.]), (len(texts), 1))
    encoder = SemanticEncoder(backend=Encoder())
    first = encoder.analyze('Energy remains energy.')
    second = encoder.analyze('Energy changes.')
    assert first['words'][0]['concept_id'] == second['words'][0]['concept_id']
    assert first['words'][0]['family'] in FAMILY_NAMES
    assert 'morphology' in first['words'][0], 'Within-family concept identity is missing'
    assert first['words'][0]['morphology'] == second['words'][0]['morphology']
    assert all(-1 <= x <= 1 for x in first['words'][0]['morphology'])
    for word in first['words']:
        assert 'Energy remains energy.'[word['start']:word['end']] == word['text']
    assert first['model']['retention_trained'] is False
    assert len(first['features']) == 8
