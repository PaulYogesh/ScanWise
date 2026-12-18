"""Run 18 original CUDA-only ResNet fits in a disposable full-reproduction copy."""
import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SPECS=('AsCast','Q980_0h_WC','Q980_9h_AC')
def run(train,predict,init,seed,tag):
    out=ROOT/'literature_guided_acquisition/results/models'/tag
    if out.exists():raise FileExistsError(f'{out} exists; use a clean reproduction copy')
    cmd=[sys.executable,str(ROOT/'literature_guided_acquisition/train_unet.py'),'--train',*train,'--predict',*predict,
         '--init',init,'--seed',str(seed),'--tag',tag]
    subprocess.run(cmd,cwd=ROOT,check=True)
for test in SPECS:
    train=[s for s in SPECS if s!=test]
    run(train,[test],'random',11,f'outer_{test}_random_s11')
    for seed in (11,23,37):run(train,[test],'micronet',seed,f'outer_{test}_micronet_s{seed}')
for outer in SPECS:
    remaining=[s for s in SPECS if s!=outer]
    for train,predict in ((remaining[0],remaining[1]),(remaining[1],remaining[0])):
        run([train],[predict],'micronet',11,f'inner_outer_{outer}_{train}_to_{predict}')
