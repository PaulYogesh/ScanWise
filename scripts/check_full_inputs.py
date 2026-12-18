"""Check externally obtained inputs for full reproduction without reading masks."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
index=ROOT/'starter/data/processed/index.json'
weights=ROOT/'literature_guided_acquisition/weights/resnet34_micronet_weights.pth'
if not index.exists():raise SystemExit('missing starter/data/processed/index.json; see docs/REPRODUCIBILITY.md')
data=json.loads(index.read_text());assert len(data['regions'])==12
for r in data['regions']:
    roi=r['roi'];assert (ROOT/'starter/data/processed/labels'/f'{roi}.npy').exists()
    for view in ('bse_low','bse_high','se_low','se_high'):
        assert (ROOT/'starter/data/processed/images'/f'{roi}__{view}.npy').exists()
if not weights.exists():raise SystemExit('missing MicroNet encoder weights; see docs/REPRODUCIBILITY.md')
h=hashlib.sha256(weights.read_bytes()).hexdigest()
expected=json.loads((ROOT/'literature_guided_acquisition/protocol/FREEZE.json').read_text())['micronet_weights_sha256']
if h!=expected:raise SystemExit(f'weight SHA256 mismatch: {h}')
print('PASS: 12 processed regions, four views each, reference files and pinned MicroNet weight present')
