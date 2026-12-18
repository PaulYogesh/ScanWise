"""Reproduce six grouped random-ResNet inner runs in this directory only."""
import argparse, sys, shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'literature_guided_acquisition'))
import train_unet as t

def main():
    t.ROOT=HERE
    specs=('AsCast','Q980_0h_WC','Q980_9h_AC')
    for train in specs:
        for predict in specs:
            if train==predict:continue
            tag=f'fusion_inner_{train}_to_{predict}'
            transient=HERE/'results/models'/tag
            dest=HERE/'results/inner_random'/tag
            if dest.exists() or transient.exists():raise FileExistsError(dest)
            t.run(argparse.Namespace(train=[train],predict=[predict],init='random',seed=11,iters=300,tag=tag))
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.move(str(transient),str(dest))

if __name__=='__main__':main()
