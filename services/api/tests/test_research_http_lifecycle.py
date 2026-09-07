"""Full HTTP lifecycle with an isolated clock and explicitly non-real neural fixture."""
from fastapi.testclient import TestClient
from synesthesia_api.app import create_app
from synesthesia_api.research_store import ResearchStore


class FixtureEngine:
    def health(self):
        return {'status':'ok', 'model_loaded':True, 'device_route':'fixture'}

    def analyze(self, text, *, motion=False):
        return {'model': {'mode':'software-fixture'}, 'policy_version':'fixture',
                'research_features': {'values':[0.] * 32, 'version':'fixture'}}


def test_http_study_lifecycle_and_profile_export(tmp_path, monkeypatch):
    now=[1000.]; stores=[]
    def factory(path):
        value=ResearchStore(path,clock=lambda:now[0]);stores.append(value);return value
    monkeypatch.setenv('SYNESTHESIA_RESEARCH_DB',str(tmp_path/'http.sqlite'))
    monkeypatch.setattr('synesthesia_api.research_routes.ResearchStore',factory)
    with TestClient(create_app(analyzer=FixtureEngine())) as client:
        assert client.get('/v1/research/state').status_code == 200
        upload=client.post('/v1/research/import',files={'file':('fixture.txt',b'Energy causes motion. Evidence shows that 37 particles moved.\n'*60)})
        assert upload.status_code == 200, upload.text
        book=upload.json()
        response=client.post('/v1/research/enroll',json={'book_id':book['id'],'track':'strict','days':1})
        assert response.status_code==200,response.text
        study=response.json();key=study['id'];owner=client.cookies.get('syn_research');store=stores[0]
        for trial in study['trials']:
            prepared=client.post(f'/v1/research/studies/{key}/prepare',json={});assert prepared.status_code==200,prepared.text
            started=client.post(f'/v1/research/studies/{key}/start',json={});assert started.status_code==200,started.text
            assert client.post(f'/v1/research/studies/{key}/finish',json={}).status_code==409
            for _ in range(int(trial['seconds_required']//2)+2):
                now[0]+=2;assert client.post(f'/v1/research/studies/{key}/tick',json={'visible':True}).status_code==200
            assert client.post(f'/v1/research/studies/{key}/start',json={}).status_code==409, 'Consumed exposure must remain concealed before finish acknowledgement'
            assert client.post(f'/v1/research/studies/{key}/finish',json={}).status_code==200
        assert client.post('/v1/research/studies/'+key+'/start',json={}).status_code==409, 'A completed exposure must not be revealed again'
        assert client.get(f'/v1/research/studies/{key}/questions').status_code==409
        assert client.get('/v1/research/export').status_code==409
        now[0]+=86401
        assert client.post(f'/v1/research/studies/{key}/answer',json={'index':0,'answer':'37'}).status_code==409
        assert client.post(f'/v1/research/studies/{key}/recall',json={'answer':'Software fixture, not a human memory outcome.','comprehension':'An energy relation.','application':'A motor.'}).status_code==200
        questions=client.get(f'/v1/research/studies/{key}/questions').json()
        assert all('expected' not in q for q in questions)
        for trial in store.get(owner,key)['trials']:
            index=trial['index'];answer=trial['expected']
            response=client.post(f'/v1/research/studies/{key}/answer',json={'index':index,'answer':answer,'confidence':50})
            assert response.status_code==200,response.text
            assert client.post(f'/v1/research/studies/{key}/answer',json={'index':index,'answer':'edited'}).status_code==409
        finished=client.get('/v1/research/state').json()['studies'][0]
        assert finished['status']=='complete' and all(t['score']==1 for t in finished['trials'])
        assert client.post(f'/v1/research/studies/{key}/self-rate',json={'recall_rating':50,'comprehension_rating':50,'application_rating':50,'false_memories':2}).status_code==200
        assert client.get('/v1/research/export').status_code==200
        assert client.post('/v1/research/fit',json={'track':'strict','days':1}).json()['outcomes']==0, 'Fixtures must not qualify as real neural outcomes'
        assert client.delete('/v1/research/books/'+book['id']).status_code==200
        state=client.get('/v1/research/state').json();assert state['books']==[] and state['studies']==[]
