from fastapi.testclient import TestClient
from synesthesia_api.app import create_app


def test_research_routes_are_private_and_never_leak_future_answers(tmp_path, monkeypatch):
    monkeypatch.setenv('SYNESTHESIA_RESEARCH_DB', str(tmp_path / 'api.sqlite'))
    client = TestClient(create_app())
    state = client.get('/v1/research/state')
    assert state.status_code == 200, 'research API missing'
    assert state.json()['studies'] == []
    bad = client.post('/v1/research/import', headers={'Origin': 'https://evil.example'}, files={'file': ('x.txt', b'Private source')})
    assert bad.status_code == 403
    book = client.post('/v1/research/import', files={'file': ('x.txt', ('Evidence explains 37 particles in motion.\n'*100).encode())}).json()
    foreign = TestClient(create_app())
    foreign.get('/v1/research/state')
    assert foreign.get('/v1/research/books/' + book['id']).status_code == 404
    enrolled = client.post('/v1/research/enroll', json={'book_id': book['id'], 'track': 'strict', 'days': 1})
    assert enrolled.status_code == 200
    assert 'expected' not in enrolled.text
    key = enrolled.json()['id']
    assert client.get(f'/v1/research/studies/{key}/questions').status_code == 409
    assert client.get('/v1/research/export').status_code == 409  # no answer leaks during a trial
    assert client.post('/v1/research/fit', json={'track':'strict','days':1}).json()['status'] == 'untrained'
