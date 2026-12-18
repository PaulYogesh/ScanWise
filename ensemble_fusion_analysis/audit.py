"""Independent numerical/provenance checks, without importing analyze.py."""
import csv, json, itertools, hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import zoom
import torch.nn.functional as F
import torch

H=Path(__file__).resolve().parent; B=H.parent; R=H/'results'
def read(name):
    with (R/name).open(newline='') as f:return list(csv.DictReader(f))
def close(a,b,t=1e-6): assert abs(float(a)-float(b))<t,(a,b)
def main():
    frozen='2a86d6a5a18f249fd3ce1b5b169f412693240c4091c276fc604e90beefde0afe'
    assert hashlib.sha256((H/'PROTOCOL.md').read_bytes()).hexdigest()==frozen
    previous=B/'literature_guided_acquisition'; manifest=json.loads((previous/'results/manifest.json').read_text())['files'];assert manifest
    for relative,info in manifest.items():
        path=previous/relative;assert path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']
    index=json.loads((B/'starter/data/processed/index.json').read_text())['regions']; assert len(index)==12
    specs={r['roi']:r['specimen'] for r in index}; rois=sorted(specs)
    for r in index:
        assert r['crop_yxhw'][2:]==[1024,1024]
        for view in ('bse_low','bse_high'):
            a=np.load(B/'starter/data/processed/images'/f"{r['roi']}__{view}.npy",mmap_mode='r',allow_pickle=False)
            assert a.shape==(1024,1024)
    inv=read('inventory.csv'); assert len(inv)==144
    for r in inv:
        roi=r['roi']; spec=specs[roi]; assert r['specimen']==spec and r['train_excludes_test']=='True'
        y=np.load(B/'starter/data/processed/labels'/f'{roi}.npy',allow_pickle=False); assert y.shape==(1024,1024)
        close(y.mean(),r['reference_fraction'],1e-8)
        path=B/r['path']; assert path.exists() and path.is_file()
        if r['model']!='rf':
            run=(B/'adaptive_acquisition/results/unet'/f'outer_{spec}'/'run.json') if r['model']=='compact' else (B/'literature_guided_acquisition/results/models'/f"outer_{spec}_{r['model']}"/'run.json')
            meta=json.loads(run.read_text()); assert meta['predict']==[spec] and spec not in meta['train']
    for d in (R/'inner_random').iterdir():
        if not d.is_dir():continue
        m=json.loads((d/'run.json').read_text()); assert len(m['train'])==len(m['predict'])==1 and m['train'][0]!=m['predict'][0] and m['device']=='cuda:0'
    prior=read('measurement_per_roi.csv'); assert len(prior)==480
    p={(r['roi'],r['view'],r['estimator']):r for r in prior}; assert len(p)==480
    for r in prior:
        close(100*(float(r['pred_fraction'])-float(r['reference_fraction'])),r['signed_pp'])
        close(abs(float(r['signed_pp'])),r['abs_pp']); assert int(r['tolerance_5pp'])==int(float(r['abs_pp'])<=5)
    weights=read('training_only_weights.csv'); assert len(weights)==90
    groups={}
    for w in weights:groups.setdefault((w['outer'],w['view'],w['group'],w['method']),[]).append(float(w['weight']))
    for w in groups.values():close(sum(w),1);assert min(w)>=0
    source=[r for r in read('measurement_per_roi.csv') if r['estimator']=='micronet_ensemble']
    old={(r['roi'],r['view']):r for r in csv.DictReader((B/'literature_guided_acquisition/results/measurement_per_roi.csv').open()) if r['model']=='resnet_micronet_ensemble' and r['fraction_kind']=='hard'}
    for r in source:close(r['pred_fraction'],old[r['roi'],r['view']]['prediction_fraction'])
    for roi in rois:
        for view in ('bse_low','bse_high'):
            z=[float(p[roi,view,k]['pred_fraction']) for k in ('compact','random_s11','micronet_s11','rf')]
            close(p[roi,view,'A_equal_fraction']['pred_fraction'],np.mean(z));close(p[roi,view,'B_median_fraction']['pred_fraction'],np.median(z))
            spec=specs[roi]
            paths=[B/'adaptive_acquisition/results/unet'/f'outer_{spec}'/'prob'/f'{roi}__{view}.npy',
                   B/'literature_guided_acquisition/results/models'/f'outer_{spec}_random_s11'/'prob'/f'{roi}__{view}.npy',
                   B/'literature_guided_acquisition/results/models'/f'outer_{spec}_micronet_s11'/'prob'/f'{roi}__{view}.npy']
            maps=[]
            for path in paths:
                a=np.load(path,allow_pickle=False);a=a.astype(np.float32)/(255 if a.dtype==np.uint8 else 1)
                maps.append(F.interpolate(torch.from_numpy(a)[None,None],size=(1024,1024),mode='bilinear',align_corners=False)[0,0].numpy())
            candidate=np.median(np.stack(maps),axis=0)>=.5
            close(p[roi,view,'B_median_pixel']['pred_fraction'],candidate.mean(),1e-5)
    scores={r['roi']:float(r['ensemble_uncertainty']) for r in csv.DictReader((B/'literature_guided_acquisition/results/policy_scores_no_labels.csv').open())}
    subsets=read('random_subsets.csv'); assert len(subsets)==960
    sub={(r['estimator'],r['specimen'],int(r['k']),r['subset']):float(r['mae_pp']) for r in subsets}; assert len(sub)==960
    curve=read('budget_curve.csv'); assert len(curve)==100
    decisions=read('allocation_per_roi.csv'); assert len(decisions)==1200
    dec={(r['estimator'],int(r['k']),r['roi']):r for r in decisions}
    for r in curve:
        model=r['estimator']; k=int(r['k']);vals=[];rand=[];oracles=[]
        for spec in sorted(set(specs.values())):
            rr=sorted([roi for roi in rois if specs[roi]==spec]); top=set(sorted(rr,key=lambda z:(-scores[z],z))[:k]); errors=[]
            for roi in rr:
                z=dec[model,k,roi]; view='bse_high' if roi in top else 'bse_low'
                assert z['view']==view and int(z['upgraded'])==int(roi in top)
                e=100*abs(float(p[roi,view,model]['pred_fraction'])-float(p[roi,view,model]['reference_fraction']))
                close(z['abs_pp'],e); errors.append(e)
            vals.append(np.mean(errors))
            possible=[]
            for combo in itertools.combinations(rr,k):
                key='|'.join(combo);e=np.mean([100*abs(float(p[roi,'bse_high' if roi in combo else 'bse_low',model]['pred_fraction'])-float(p[roi,'bse_low',model]['reference_fraction'])) for roi in rr])
                close(sub[model,spec,k,key],e);possible.append(e)
            rand.append(possible);oracles.append(min(possible))
        macro=np.array([np.mean(x) for x in itertools.product(*rand)])
        close(r['disagreement_mae_pp'],np.mean(vals));close(r['random_median_pp'],np.median(macro));close(r['random_min_pp'],min(macro));close(r['random_max_pp'],max(macro));close(r['oracle_pp'],np.mean(oracles));assert int(r['random_n'])==len(macro)
    out=dict(status='pass',protocol_sha256=frozen,literature_manifest_files_verified=len(manifest),outer_inventory=len(inv),inner_random_runs=6,weight_groups=len(groups),measurement_rows=len(prior),allocation_rows=len(decisions),subset_rows=len(subsets),curve_rows=len(curve),independent_subset_and_macro_recomputations='pass')
    (R/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
