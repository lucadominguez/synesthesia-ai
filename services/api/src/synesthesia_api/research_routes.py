"""Research API. Browser identity is private to this deployment, not cross-device auth."""
from __future__ import annotations
import os
import re
import secrets
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from .research_content import MAX_UPLOAD, import_book
from .research_store import ResearchStore
from .research_learning import fit_policies, recommend
from .semantic import SemanticEncoder, FAMILY_NAMES

TRAINING = [('energy', 'matter'), ('organism', 'life'), ('friendship', 'people'), ('mountains', 'place'),
            ('yesterday', 'time'), ('percentage', 'quantity'), ('memory', 'thought'), ('movement', 'action')]


class Input(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    text: str = Field(default='', max_length=2000)
    book_id: str = Field(default='', max_length=64)
    track: str = Field(default='trained', max_length=16)
    days: int = Field(default=1, ge=1, le=30)
    index: int = Field(default=0, ge=0, le=10000)
    visible: bool = True
    neural: bool = False
    answer: str = Field(default='', max_length=10000)
    comprehension: str = Field(default='', max_length=10000)
    application: str = Field(default='', max_length=10000)
    confidence: int = Field(default=50, ge=0, le=100)
    choices: list[str] = Field(default_factory=list, max_length=8)
    family: str = Field(default='', max_length=20)
    concept_id: str = Field(default='', max_length=24)
    recall_rating: int = Field(default=0, ge=0, le=100)
    comprehension_rating: int = Field(default=0, ge=0, le=100)
    application_rating: int = Field(default=0, ge=0, le=100)
    false_memories: int = Field(default=0, ge=0, le=10000)


def public_study(s):
    hidden = {'prepared', 'question', 'expected'}
    return {**{k: v for k, v in s.items() if k != 'trials'},
            'trials': [{k: v for k, v in t.items() if k not in hidden or (s['status'] == 'complete' and k != 'prepared')} for t in s['trials']]}


def install_research(app, engine, inference_lock):
    from threading import Lock
    from starlette.concurrency import run_in_threadpool
    from xml.etree.ElementTree import ParseError
    from defusedxml.common import DefusedXmlException
    router = APIRouter(prefix='/v1/research')
    state = {}
    init_lock, semantic_lock = Lock(), Lock()
    db_path = Path(os.environ.get('SYNESTHESIA_RESEARCH_DB', 'data/derived/memory-research.sqlite'))

    def store():
        if 'store' not in state:
            with init_lock:
                if 'store' not in state:
                    state['store'] = ResearchStore(db_path)
        return state['store']

    def encoder():
        if 'encoder' not in state:
            state['encoder'] = SemanticEncoder()
        return state['encoder']

    @app.middleware('http')
    async def research_boundary(request, call_next):
        if request.url.path.startswith('/v1/research'):
            origin = request.headers.get('origin')
            if origin and urlsplit(origin).netloc != request.headers.get('host'):
                return JSONResponse({'detail': 'Same-origin access required.'}, status_code=403)
            if int(request.headers.get('content-length', '0')) > MAX_UPLOAD + 65536:
                return JSONResponse({'detail': 'Upload too large.'}, status_code=413)
            response = await call_next(request)
            response.headers['Cache-Control'] = 'no-store'
            response.headers['X-Content-Type-Options'] = 'nosniff'
            return response
        return await call_next(request)

    def owner(request: Request):
        key = request.cookies.get('syn_research', '')
        try:
            if not re.fullmatch('[a-f0-9]{64}', key):
                raise KeyError()
            store().get(key, 'profile')
        except KeyError as error:
            raise HTTPException(401, 'Open the research workspace to start a private browser profile.') from error
        return key

    def safe(fn, *args):
        try:
            return fn(*args)
        except KeyError as error:
            raise HTTPException(404, 'Record not found in this browser profile.') from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    def payload(text, overrides, neural=False):
        if neural and not inference_lock.acquire(blocking=False):
            raise HTTPException(429, 'Inference is busy. Retry shortly.')
        try:
            with semantic_lock:
                result = {'semantic': encoder().analyze(text, overrides)}
            if neural:
                result['neural'] = engine.analyze(text, motion=False)
            return result
        except (ValueError, RuntimeError, TypeError) as error:
            raise HTTPException(503, str(error)) from error
        finally:
            if neural:
                inference_lock.release()

    @router.get('/state')
    def overview(request: Request, response: Response):
        try:
            key = owner(request)
        except HTTPException:
            key = store().new_owner()
            response.set_cookie('syn_research', key, max_age=31536000, httponly=True, samesite='strict', secure=request.url.scheme == 'https')
        return {'profile': store().get(key, 'profile'), 'now': store().clock(),
                'books': [{k: b[k] for k in ('id', 'title', 'coverage', 'warnings', 'seen')} | {'passages': len(b['passages'])} for b in store().all(key, 'book')],
                'studies': [public_study(s) for s in store().all(key, 'study')],
                'fits': store().all(key, 'fit'), 'training': [w for w, _ in TRAINING], 'families': FAMILY_NAMES}

    @router.post('/import')
    async def upload(file: UploadFile, key=Depends(owner)):
        data = await file.read(MAX_UPLOAD + 1)
        await file.close()
        try:
            return await run_in_threadpool(lambda: safe(lambda: store().add_book(key, import_book(file.filename or 'book.txt', data))))
        except (ParseError, DefusedXmlException) as error:
            raise HTTPException(422, 'Invalid or unsafe EPUB XML.') from error

    @router.get('/books/{book_id}')
    def book(book_id: str, key=Depends(owner)):
        b = safe(store().get, key, book_id)
        if any(s['book_id'] == book_id and s['status'] != 'complete' for s in store().all(key, 'study')):
            raise HTTPException(409, 'Source rereading is locked until the study assessment finishes.')
        b['seen'] = True
        store().put(key, book_id, 'book', b)
        return b

    @router.delete('/books/{book_id}')
    def delete(book_id: str, key=Depends(owner)):
        safe(store().delete_book, key, book_id)
        return {'deleted': book_id}

    @router.post('/presentation')
    def present(body: Input, key=Depends(owner)):
        profile = store().get(key, 'profile')
        result = payload(body.text, profile['overrides'], body.neural)
        fits = store().all(key, 'fit')
        if fits and body.neural:
            result['personalization'] = recommend(fits[-1], result['semantic']['features'], result['neural']['research_features']['values'])
        return result

    @router.post('/cue')
    def cue(body: Input, key=Depends(owner)):
        if body.family not in FAMILY_NAMES or not re.fullmatch('[a-f0-9]{24}', body.concept_id):
            raise HTTPException(422, 'Invalid concept or family.')
        with store().lock:
            profile = store().get(key, 'profile')
            profile['overrides'][body.concept_id] = body.family
            store().put(key, 'profile', 'profile', profile)
            with store().db:
                store().db.execute("DELETE FROM records WHERE owner=? AND kind='fit'", (key,))
        return profile

    @router.post('/train-code')
    def train_code(body: Input, key=Depends(owner)):
        if len(body.choices) != len(TRAINING) or any(c not in FAMILY_NAMES for c in body.choices):
            raise HTTPException(422, 'Answer all eight code-recognition items.')
        score = sum(c == expected for c, (_, expected) in zip(body.choices, TRAINING))
        with store().lock:
            profile = store().get(key, 'profile')
            profile.update(trained=score >= 6 or profile['trained'], training_score=score, training_at=store().clock())
            store().put(key, 'profile', 'profile', profile)
        return {'score': score, 'total': 8, 'trained': profile['trained'], 'answers': dict(TRAINING),
                'interpretation': 'Authored unrelated cue-recognition exercise, not a validated mnemonic training intervention.'}

    @router.post('/enroll')
    def enroll(body: Input, key=Depends(owner)):
        return public_study(safe(store().enroll, key, body.book_id, body.track, body.days))

    @router.get('/studies/{study_id}/questions')
    def questions(study_id: str, key=Depends(owner)):
        return safe(store().questions, key, study_id)

    @router.post('/studies/{study_id}/{action}')
    def command(study_id: str, action: str, body: Input, key=Depends(owner)):
        s = safe(store().get, key, study_id)
        if action in ('prepare', 'start'):
            s, t = safe(store()._current, key, study_id)
            b = store().get(key, s['book_id'])
            p = b['passages'][t['passage']]
            text = b['text'][p['start']:p['end']]
            if action == 'prepare':
                if 'prepared' not in t:
                    safe(store().prepare, key, study_id, payload(text, s['cue_overrides'], True))
                return {'prepared': True, 'condition': t['condition'], 'seconds_required': t['seconds_required']}
            s = safe(store().start, key, study_id)
            return {'text': text, 'condition': t['condition'], 'payload': s['trials'][s['index']]['prepared']}
        if action == 'tick':
            return safe(store().tick, key, study_id, body.visible)
        if action == 'finish':
            return public_study(safe(store().finish, key, study_id))
        if action == 'recall':
            return public_study(safe(store().recall, key, study_id, body.answer, body.comprehension, body.application))
        if action == 'answer':
            return public_study(safe(store().answer, key, study_id, body.index, body.answer, body.confidence))
        if action == 'practice':
            if s['track'] != 'assisted' or s['status'] != 'waiting' or not 0 <= body.index < len(s['trials']):
                raise HTTPException(409, 'Practice is only available between assisted reading and its delayed test.')
            t = s['trials'][body.index]
            s.setdefault('practice', []).append({'index': body.index, 'at': store().clock(), 'answer': body.answer})
            store().put(key, study_id, 'study', s)
            return {'prompt': t['question'], 'expected': t['expected'] if body.answer else None}
        if action == 'self-rate':
            if s['status'] != 'complete':
                raise HTTPException(409, 'Complete the assessment before source-assisted self-rating.')
            s['self_report'] = {k: getattr(body, k) for k in ('recall_rating', 'comprehension_rating', 'application_rating', 'false_memories')}
            return public_study(store().put(key, study_id, 'study', s))
        raise HTTPException(404, 'Unknown research action.')

    @router.post('/fit')
    def fit(body: Input, key=Depends(owner)):
        rows = []
        current_overrides = store().get(key, 'profile')['overrides']
        for s in store().all(key, 'study'):
            if s['status'] != 'complete' or (s['track'], s['days']) != (body.track, body.days) or s['cue_overrides'] != current_overrides:
                continue
            for t in s['trials']:
                if t.get('resumes', 0):
                    continue  # Reopening an interrupted passage is not a strict first exposure.
                p = t['prepared']
                if p.get('neural', {}).get('model', {}).get('mode') != 'real':
                    continue  # Software fixtures never become human training evidence.
                rows.append({'book_hash': s['book_hash'], 'passage_hash': p['semantic'].get('source_sha256'),
                             'condition': t['condition'], 'semantic': p['semantic']['features'],
                             'neural': p['neural']['research_features']['values'], 'score': t['score'], 'track': s['track'], 'days': s['days']})
        result = safe(fit_policies, rows)
        result.update(id=secrets.token_hex(16), created_at=store().clock())
        if result['status'] == 'fitted':
            store().put(key, result['id'], 'fit', result)
        return result

    @router.get('/export')
    def export(key=Depends(owner)):
        if any(s['status'] != 'complete' for s in store().all(key, 'study')):
            raise HTTPException(409, 'Full source/answer export unlocks after active studies finish. Delete the book to cancel a study.')
        return store().export(key)

    app.include_router(router)
