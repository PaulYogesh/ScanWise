"""Run the nine original grouped compact U-Net fits in a disposable full-reproduction copy."""
import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SPECS=('AsCast','Q980_0h_WC','Q980_9h_AC')
def run(train,predict,tag):
    out=ROOT/'adaptive_acquisition/results/unet'/tag
    if out.exists():raise FileExistsError(f'{out} exists; use a clean reproduction copy')
    cmd=[sys.executable,str(ROOT/'adaptive_acquisition/scripts/unet.py'),'--train',*train,'--predict',*predict,'--tag',tag]
    subprocess.run(cmd,cwd=ROOT/'adaptive_acquisition/scripts',check=True)
for test in SPECS:run([s for s in SPECS if s!=test],[test],f'outer_{test}')
for train in SPECS:
    for predict in SPECS:
        if train!=predict:run([train],[predict],f'inner_tr-{train}_pr-{predict}')
