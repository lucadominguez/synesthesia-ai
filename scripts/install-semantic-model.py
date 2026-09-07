"""Fetch only the pinned, license-recorded semantic files; verify before replacement."""
from pathlib import Path
import hashlib
import urllib.request
from synesthesia_api.semantic import FILES, REVISION

root = Path('models/cache/semantic-minilm')
root.mkdir(parents=True, exist_ok=True)
for name, expected in FILES.items():
    target = root / name
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        print(name, 'verified cached')
        continue
    remote = 'onnx/' + name if name.endswith('.onnx') else name
    temporary = root / (name + '.partial')
    urllib.request.urlretrieve(f'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REVISION}/{remote}', temporary)
    if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
        temporary.unlink()
        raise SystemExit('Model checksum mismatch')
    temporary.replace(target)
    print(name, 'downloaded and verified')
