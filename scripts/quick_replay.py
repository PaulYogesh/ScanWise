"""No-network, no-training quick replay from derived per-region CSVs."""
import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mic319.replay import replay,verify_against_archived
from mic319.plot import create_svg

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'replay_results')
    args=parser.parse_args()
    output = args.output.resolve()
    protected = (ROOT / "results", ROOT / "inputs")
    files = ("budget_curve.csv", "allocation_per_roi.csv", "allocation_per_specimen.csv",
             "random_subsets.csv", "cost_error.svg")
    if any(output.is_relative_to(folder.resolve()) for folder in protected):
        parser.error("protected archive or input path")
    if any((output / name).is_symlink() or
           ((output / name).is_file() and (output / name).stat().st_nlink > 1)
           for name in files):
        parser.error("protected linked output file")
    result=replay(ROOT,args.output)
    checked=verify_against_archived(ROOT,args.output)
    create_svg(args.output/'budget_curve.csv',args.output/'cost_error.svg')
    print(f"PASS: {result['regions']} regions, {result['models']} candidates, {result['curve_rows']} curve rows, {result['subsets']} exact subsets; {checked} archived rows matched")
    print(args.output/'cost_error.svg')

if __name__=='__main__':main()
