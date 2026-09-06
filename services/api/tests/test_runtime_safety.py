import concurrent.futures
import threading

from fastapi.testclient import TestClient
from synesthesia_api.app import create_app


def test_busy_inference_is_rejected_without_blocking_health():
    entered = threading.Event()
    release = threading.Event()
    class Engine:
        def health(self): return {"status": "ok"}
        def analyze(self, text, *, motion):
            entered.set()
            assert release.wait(4)
            return {"ok": True}
    with TestClient(create_app(analyzer=Engine())) as client:
        with concurrent.futures.ThreadPoolExecutor() as pool:
            first = pool.submit(client.post, "/v1/analyze", json={"text": "first"})
            assert entered.wait(2)
            try:
                second = client.post("/v1/analyze", json={"text": "second"})
                assert second.status_code == 429
                assert client.get("/healthz").status_code == 200
            finally:
                release.set()
            assert first.result().status_code == 200


def test_bounded_unicode_inputs_fail_before_inference():
    client = TestClient(create_app())
    for text in ["\ud800", "word "*121, "\x00hello", "!!!"]:
        response = client.post("/v1/analyze", content=__import__("json").dumps({"text": text}), headers={"content-type": "application/json"})
        assert response.status_code == 422
