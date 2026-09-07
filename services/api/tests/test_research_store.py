"""Real persistence and protocol state transitions, isolated test clock, no live data."""
import importlib.util
import pytest


def test_durable_private_randomized_protocol_and_delayed_answers(tmp_path):
    assert importlib.util.find_spec('synesthesia_api.research_store'), 'research lifecycle missing'
    from synesthesia_api.research_store import ResearchStore
    from synesthesia_api.research_content import import_book
    now = [1000.]
    store = ResearchStore(tmp_path / 'test.sqlite', clock=lambda: now[0])
    owner = store.new_owner()
    book = store.add_book(owner, import_book('book.txt', ('Energy causes motion. Evidence shows that 37 particles moved.\n' * 60).encode()))
    with pytest.raises(KeyError):
        store.get('someone-else', book['id'])
    study = store.enroll(owner, book['id'], 'strict', 1)
    assert set(t['condition'] for t in study['trials']) == {'plain', 'continuous', 'spatial', 'stable'}
    for trial in study['trials']:
        store.prepare(owner, study['id'], {'semantic': {'features': [0.125]*8}, 'neural': {'research_features': {'values': [0.]*32}}})
        store.start(owner, study['id'])
        with pytest.raises(ValueError):
            store.finish(owner, study['id'])
        for _ in range(50):
            now[0] += 2
            store.tick(owner, study['id'], True)
        assert store.get(owner, study['id'])['trials'][trial['index']]['active_seconds'] <= trial['seconds_required']
        store.finish(owner, study['id'])
    assert store.get(owner, study['id'])['status'] == 'waiting'
    with pytest.raises(ValueError):
        store.recall(owner, study['id'], 'Remembered energy', 'Explanation', 'Application')
    now[0] += 86400
    store.recall(owner, study['id'], 'Remembered energy', 'Explanation', 'Application')
    for question in store.questions(owner, study['id']):
        assert 'answer' not in question
        store.answer(owner, study['id'], question['index'], 'wrong', 80)
    result = store.get(owner, study['id'])
    assert result['status'] == 'complete'
    assert all(t['score'] == 0 for t in result['trials'])
    with pytest.raises(ValueError):
        store.answer(owner, study['id'], 0, 'replacement', 100)
    reopened = ResearchStore(tmp_path / 'test.sqlite', clock=lambda: now[0])
    assert reopened.get(owner, study['id'])['status'] == 'complete'
    assert len(reopened.export(owner)['books']) == 1
    reopened.delete_book(owner, book['id'])
    with pytest.raises(KeyError):
        reopened.get(owner, study['id'])
