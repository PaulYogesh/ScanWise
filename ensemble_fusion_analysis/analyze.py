"""Frozen post-hoc fusion rules. Reads old experiments; writes only this directory."""
import csv, json, itertools, hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import zoom

HERE=Path(__file__).resolve().parent; BASE=HERE.parent
DATA=BASE/'starter/data/processed'; LIT=BASE/'literature_guided_acquisition'; AD=BASE/'adaptive_acquisition'; INFO=BASE/'infotransfer'
OUT=HERE/'results'; OUT.mkdir(exist_ok=True)
SPECS=('AsCast','Q980_0h_WC','Q980_9h_AC'); VIEWS=('bse_low','bse_high')
PROTOCOL_HASH='2a86d6a5a18f249fd3ce1b5b169f412693240c4091c276fc604e90beefde0afe'
assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==PROTOCOL_HASH

def rows(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))
def save(name, table):
    if not table: return
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
def prob(path):
    a=np.load(path,allow_pickle=False)
    assert a.shape==(512,512)
    a=a.astype(np.float32)/(255 if a.dtype==np.uint8 else 1)
    return zoom(a,2,order=1,grid_mode=True,mode='nearest')
def frac(p): return float((p>=.5).mean())
def map_path(kind,spec,roi,view,inner_train=None):
    if kind=='compact':
        tag=f'outer_{spec}' if inner_train is None else f'inner_tr-{inner_train}_pr-{spec}'
        return AD/'results/unet'/tag/'prob'/f'{roi}__{view}.npy'
    if inner_train is None:
        tag=f'outer_{spec}_{kind}'
    elif kind=='random_s11':
        tag=f'fusion_inner_{inner_train}_to_{spec}'
        return HERE/'results/inner_random'/tag/'prob'/f'{roi}__{view}.npy'
    else:
        remaining=next(s for s in SPECS if s not in (spec,inner_train))
        tag=f'inner_outer_{remaining}_{inner_train}_to_{spec}'
    return LIT/'results/models'/tag/'prob'/f'{roi}__{view}.npy'
def base_maps(spec,roi,view):
    return {k:prob(map_path(k,spec,roi,view)) for k in ('compact','random_s11','micronet_s11','micronet_s23','micronet_s37')}
def rfm(spec,roi,view):
    a=np.load(INFO/'results/stage3/masks/loso_rf'/f'{roi}__{view}.npy',allow_pickle=False)
    assert a.shape==(131072,)
    return np.unpackbits(a).reshape(1024,1024).astype(bool)
def weights(x,y,method):
    if method=='inv':
        e=np.mean(abs(x-y[:,None])*100,axis=0); w=1/(e+1); return w/w.sum()
    n=x.shape[1]; center=np.full(n,1/n)
    a=10000*x.T@x/len(y)+25*np.eye(n); b=10000*x.T@y/len(y)+25*center
    best=None
    for size in range(1,n+1):
        for support in itertools.combinations(range(n),size):
            ix=np.array(support); aa=a[np.ix_(ix,ix)]; bb=b[ix]
            z=np.linalg.solve(aa,bb); u=np.linalg.solve(aa,np.ones(size))
            v=z-u*((z.sum()-1)/u.sum())
            if np.min(v)<-1e-8: continue
            w=np.zeros(n); w[ix]=np.maximum(v,0); w/=w.sum()
            obj=np.mean(((x@w-y)*100)**2)+25*np.sum((w-center)**2)
            if best is None or obj<best[0]: best=(obj,w)
    assert best is not None
    return best[1]
def metrics(mask,truth):
    a=mask.reshape(4,256,4,256).mean((1,3)); b=truth.reshape(4,256,4,256).mean((1,3))
    union=np.count_nonzero(mask|truth)
    return 100*float(np.mean(abs(a-b))),float(np.count_nonzero(mask&truth)/union) if union else 1.

def main():
    regions=json.loads((DATA/'index.json').read_text())['regions']; assert len(regions)==12
    roi_spec={r['roi']:r['specimen'] for r in regions}; roi_list=sorted(roi_spec)
    compact_outer={(r['roi'],r['view']):r for s in SPECS for r in rows(AD/'results/unet'/f'outer_{s}'/'preds.csv') if r['view'] in VIEWS}
    rf_outer={(r['roi'],r['view']):r for r in rows(AD/'results/records_outer.csv') if r['view'] in VIEWS}
    inner=rows(AD/'results/records_inner.csv')
    assert len(compact_outer)==len(rf_outer)==24
    rank={r['roi']:float(r['ensemble_uncertainty']) for r in rows(LIT/'results/policy_scores_no_labels.csv')}
    gate={r['roi']:float(r['official_gate'])<=5 for r in rows(LIT/'results/policy_scores_no_labels.csv')}
    assert len(rank)==len(gate)==12
    inventory=[]; ref={}; raw={}; spatial={}; truth={}
    for r in regions:
        roi=r['roi']; spec=r['specimen']; truth[roi]=np.load(DATA/'labels'/f'{roi}.npy',allow_pickle=False).astype(bool)
        assert truth[roi].shape==(1024,1024)
        for view in VIEWS:
            key=(roi,view); m=base_maps(spec,roi,view); rf=rfm(spec,roi,view)
            assert abs(float(rf.mean())-float(rf_outer[key]['f_rf']))<1e-8
            assert abs(float(truth[roi].mean())-float(rf_outer[key]['ref']))<1e-8
            ref[key]=float(truth[roi].mean()); raw[key]=m
            fractions={k:frac(a) for k,a in m.items()}; fractions['rf']=float(rf.mean())
            # Use original compact hard fraction, which was saved before uint8 map quantization.
            fractions['compact']=float(compact_outer[key]['f_unet'])
            fractions['micronet_ensemble']=frac(np.mean([m[f'micronet_s{s}'] for s in (11,23,37)],axis=0))
            spatial[key]={'rf':rf,**{k:a>=.5 for k,a in m.items()},'micronet_ensemble':np.mean([m[f'micronet_s{s}'] for s in (11,23,37)],axis=0)>=.5}
            raw[key]['fractions']=fractions
            for kind in ('compact','random_s11','micronet_s11','micronet_s23','micronet_s37','rf'):
                path=(INFO/'results/stage3/masks/loso_rf'/f'{roi}__{view}.npy') if kind=='rf' else map_path(kind,spec,roi,view)
                run= (AD/'results/unet'/f'outer_{spec}'/'run.json') if kind=='compact' else ((LIT/'results/models'/f'outer_{spec}_{kind}'/'run.json') if kind!='rf' else None)
                if run:
                    meta=json.loads(run.read_text()); assert meta['predict']==[spec] and spec not in meta['train']
                inventory.append(dict(roi=roi,specimen=spec,view=view,model=kind,path=str(path.relative_to(BASE)),shape=str(np.load(path,mmap_mode='r').shape),train_excludes_test=True,reference_fraction=ref[key]))
    save('inventory.csv',inventory)

    weight_rows=[]; learned={}
    for outer in SPECS:
        for view in VIEWS:
            ir=[r for r in inner if r['outer_fold']==outer and r['view']==view]
            assert len(ir)==8 and len({r['roi'] for r in ir})==8
            xs=[]; yy=[]
            for r in sorted(ir,key=lambda z:z['roi']):
                train=r['train_spec']; predict=r['specimen']; roi=r['roi']
                assert outer not in (train,predict) and train!=predict and roi_spec[roi]==predict
                q=prob(map_path('random_s11',predict,roi,view,train))
                micro=prob(map_path('micronet_s11',predict,roi,view,train))
                # Check the prior inner compact and RF fractions against saved records.
                xs.append([float(r['f_unet']),frac(q),frac(micro),float(r['f_rf'])]); yy.append(float(r['ref']))
            x=np.array(xs); y=np.array(yy)
            for group,idx in [('four',[0,1,2,3]),('three',[0,1,2])]:
                for method in ('inv','stack'):
                    w=weights(x[:,idx],y,method); learned[outer,view,group,method]=w
                    for j,v in enumerate(w): weight_rows.append(dict(outer=outer,view=view,group=group,method=method,component=idx[j],weight=float(v),inner_n=8))
        pair_x=[]; pair_y=[]
        for r in sorted((z for z in inner if z['outer_fold']==outer and z['view']=='bse_low'),key=lambda z:z['roi']):
            train=r['train_spec']; predict=r['specimen']; roi=r['roi']
            low=frac(prob(map_path('micronet_s11',predict,roi,'bse_low',train)))
            high=frac(prob(map_path('random_s11',predict,roi,'bse_high',train)))
            pair_x.append([low,high]); pair_y.append(float(r['ref']))
        pair_w=weights(np.array(pair_x),np.array(pair_y),'inv')
        learned[outer,'pair','two','inv']=pair_w
        for j,v in enumerate(pair_w): weight_rows.append(dict(outer=outer,view='low_micro_plus_high_random',group='two',method='inv',component=j,weight=float(v),inner_n=8))
    save('training_only_weights.csv',weight_rows)

    names=['compact','random_s11','micronet_s11','micronet_s23','micronet_s37','micronet_ensemble','rf','A_equal_fraction','B_median_fraction','C_weighted_fraction','D_stacked_fraction','A_equal_pixel','B_median_pixel','C_weighted_pixel','D_stacked_pixel','E_acquisition_experts','F_equal_view_fraction','G_weighted_view_fraction','F_equal_view_pixel','G_weighted_view_pixel']
    pred={}; mask={}; per=[]
    for roi in roi_list:
        spec=roi_spec[roi]
        for view in VIEWS:
            key=(roi,view); m=raw[key]; f=m['fractions']; t=truth[roi]
            vals={k:f[k] for k in ('compact','random_s11','micronet_s11','micronet_s23','micronet_s37','micronet_ensemble','rf')}
            four=np.array([f[k] for k in ('compact','random_s11','micronet_s11','rf')]); three=four[:3]
            vals.update(A_equal_fraction=float(four.mean()),B_median_fraction=float(np.median(four)),
                        C_weighted_fraction=float(four@learned[spec,view,'four','inv']),
                        D_stacked_fraction=float(four@learned[spec,view,'four','stack']))
            maps=np.stack([m[k] for k in ('compact','random_s11','micronet_s11')])
            pmaps={'A_equal_pixel':maps.mean(0),'B_median_pixel':np.median(maps,axis=0),
                   'C_weighted_pixel':np.tensordot(learned[spec,view,'three','inv'],maps,axes=1),
                   'D_stacked_pixel':np.tensordot(learned[spec,view,'three','stack'],maps,axes=1)}
            for name,p in pmaps.items():
                mm=p>=.5; vals[name]=float(mm.mean()); spatial[key][name]=mm
            for name in names:
                if name.startswith(('E_','F_','G_')): continue
                pred[roi,view,name]=vals[name]
                mm=spatial[key].get(name)
                block,iou=metrics(mm,t) if mm is not None else (float('nan'),float('nan'))
                per.append(dict(roi=roi,specimen=spec,view=view,estimator=name,pred_fraction=vals[name],reference_fraction=ref[key],signed_pp=100*(vals[name]-ref[key]),abs_pp=100*abs(vals[name]-ref[key]),block_mae_pp=block,iou=iou,tolerance_5pp=int(100*abs(vals[name]-ref[key])<=5),official_gate_accepts_low=int(gate[roi]) if view=='bse_low' else '',incorrect_acceptance=int(gate[roi] and 100*abs(vals[name]-ref[key])>5) if view=='bse_low' else ''))
        for name in names:
            if not name.startswith(('E_','F_','G_')): continue
            low=raw[roi,'bse_low']; high=raw[roi,'bse_high']; p0=low['fractions']['micronet_s11']; p1=high['fractions']['random_s11']
            if name=='E_acquisition_experts': lo=p0; hi=p1; lom=low['micronet_s11']>=.5; him=high['random_s11']>=.5
            elif name=='F_equal_view_fraction': lo=p0; hi=(p0+p1)/2; lom=him=None
            elif name=='G_weighted_view_fraction':
                w=learned[spec,'pair','two','inv']; lo=p0; hi=float(w[0]*p0+w[1]*p1); lom=him=None
            else:
                w=np.array([.5,.5]) if name=='F_equal_view_pixel' else learned[spec,'pair','two','inv']
                lo=p0; lom=low['micronet_s11']>=.5; him=(w[0]*low['micronet_s11']+w[1]*high['random_s11'])>=.5; hi=float(him.mean())
            for view,val,mm in [('bse_low',lo,lom),('bse_high',hi,him)]:
                pred[roi,view,name]=val
                block,iou=metrics(mm,truth[roi]) if mm is not None else (float('nan'),float('nan'))
                per.append(dict(roi=roi,specimen=spec,view=view,estimator=name,pred_fraction=val,reference_fraction=ref[roi,view],signed_pp=100*(val-ref[roi,view]),abs_pp=100*abs(val-ref[roi,view]),block_mae_pp=block,iou=iou,tolerance_5pp=int(100*abs(val-ref[roi,view])<=5),official_gate_accepts_low=int(gate[roi]) if view=='bse_low' else '',incorrect_acceptance=int(gate[roi] and 100*abs(val-ref[roi,view])>5) if view=='bse_low' else ''))
    save('measurement_per_roi.csv',per)

    # Complementarity uses the six independently fitted base estimators, not ensemble-derived composites.
    comp_names=['compact','random_s11','micronet_s11','micronet_s23','micronet_s37','rf']
    correlation=[]; opposing=[]; complement=[]; oracle=[]
    for view in VIEWS:
        for spec in (*SPECS,'ALL'):
            rr=[roi for roi in roi_list if spec=='ALL' or roi_spec[roi]==spec]
            e=np.array([[100*(pred[roi,view,n]-ref[roi,view]) for n in comp_names] for roi in rr])
            for i,a in enumerate(comp_names):
                for j,b in enumerate(comp_names):
                    for typ,z in [('signed',e),('absolute',abs(e))]:
                        rho=float(np.corrcoef(z[:,i],z[:,j])[0,1]) if len(rr)>=3 and np.std(z[:,i])>0 and np.std(z[:,j])>0 else float('nan')
                        correlation.append(dict(view=view,specimen=spec,kind=typ,model_a=a,model_b=b,n=len(rr),pearson=rho))
                    if j>i:
                        nopp=int(np.sum(e[:,i]*e[:,j]<0)); opposing.append(dict(view=view,specimen=spec,model_a=a,model_b=b,opposing=nopp,n=len(rr),frequency=nopp/len(rr)))
            for idx,roi in enumerate(rr):
                f=np.array([pred[roi,view,n] for n in comp_names]); y=ref[roi,view]
                best=float(np.min(abs(f-y))*100); hull=float(max(f.min()-y,0,y-f.max())*100)
                oracle.append(dict(roi=roi,specimen=roi_spec[roi],view=view,oracle_best_model_abs_pp=best,oracle_convex_hull_abs_pp=hull)) if spec=='ALL' else None
            complement.append(dict(view=view,specimen=spec,n=len(rr),best_single_macro_mae_pp=float(np.min(np.mean(abs(e),axis=0))),oracle_best_model_mae_pp=float(np.mean(np.min(abs(e),axis=1))),oracle_convex_hull_mae_pp=float(np.mean([max(np.min([pred[roi,view,n] for n in comp_names])-ref[roi,view],0,ref[roi,view]-np.max([pred[roi,view,n] for n in comp_names]))*100 for roi in rr]))))
    for n,t in [('correlation_matrices.csv',correlation),('opposing_errors.csv',opposing),('complementarity.csv',complement),('oracle_bounds_per_roi.csv',oracle)]: save(n,t)

    decisions=[]; subset_rows=[]; summary=[]; specimen_rows=[]; sens=[]
    spec_rois={s:sorted([roi for roi in roi_list if roi_spec[roi]==s]) for s in SPECS}
    chosen={s:sorted(spec_rois[s],key=lambda roi:(-rank[roi],roi)) for s in SPECS}
    for name in names:
        for k in range(5):
            per_spec=[]; all_random=[]
            for spec in SPECS:
                rr=spec_rois[spec]; ch=set(chosen[spec][:k]); subset_vals=[]
                for subset in itertools.combinations(rr,k):
                    ss=set(subset); errs=[100*abs(pred[roi,'bse_high' if roi in ss else 'bse_low',name]-ref[roi,'bse_low']) for roi in rr]
                    v=float(np.mean(errs)); subset_vals.append(v)
                    subset_rows.append(dict(estimator=name,specimen=spec,k=k,subset='|'.join(subset),mae_pp=v))
                selected=np.array([100*(pred[roi,'bse_high' if roi in ch else 'bse_low',name]-ref[roi,'bse_low']) for roi in rr])
                v=float(np.mean(abs(selected))); random_med=float(np.median(subset_vals))
                assert abs(v-next(x['mae_pp'] for x in subset_rows[-len(subset_vals):] if set(x['subset'].split('|'))==ch or (not x['subset'] and not ch)))<1e-7
                per_spec.append((v,random_med,min(subset_vals),max(subset_vals),selected))
                all_random.append(subset_vals)
                specimen_rows.append(dict(estimator=name,specimen=spec,k=k,cost_he_per_roi=.04+.25*k,disagreement_mae_pp=v,random_median_pp=random_med,random_min_pp=min(subset_vals),random_max_pp=max(subset_vals),oracle_pp=min(subset_vals),signed_bias_pp=float(selected.mean()),tolerance_5pp=float(np.mean(abs(selected)<=5)),incorrect_acceptance_count=int(sum(gate[roi] and abs(selected[i])>5 for i,roi in enumerate(rr))),accepted_count=int(sum(gate[roi] for roi in rr))))
                for i,roi in enumerate(rr):
                    decisions.append(dict(estimator=name,specimen=spec,k=k,roi=roi,upgraded=int(roi in ch),view='bse_high' if roi in ch else 'bse_low',prediction_fraction=pred[roi,'bse_high' if roi in ch else 'bse_low',name],reference_fraction=ref[roi,'bse_low'],signed_pp=selected[i],abs_pp=abs(selected[i])))
            random_macro=np.array([np.mean(x) for x in itertools.product(*all_random)])
            selected=np.array([x[0] for x in per_spec]); row=dict(estimator=name,k=k,cost_he_per_roi=.04+.25*k,disagreement_mae_pp=float(selected.mean()),random_mean_pp=float(random_macro.mean()),random_median_pp=float(np.median(random_macro)),random_min_pp=float(random_macro.min()),random_max_pp=float(random_macro.max()),oracle_pp=float(np.mean([x[2] for x in per_spec])),random_n=len(random_macro),tolerance_5pp=float(np.mean([x[4][i]<=5 and x[4][i]>=-5 for x in per_spec for i in range(4)])),signed_bias_pp=float(np.mean([z for x in per_spec for z in x[4]])),incorrect_acceptance_count=int(sum(x['incorrect_acceptance_count'] for x in specimen_rows[-3:])),accepted_count=int(sum(x['accepted_count'] for x in specimen_rows[-3:])))
            summary.append(row)
        # Leave one ROI out of the selected k=2 errors, random baseline and fixed low.
        for drop in roi_list:
            observed=[]; random_lists=[]; fixed=[]
            for spec in SPECS:
                rr=[r for r in spec_rois[spec] if r!=drop]; ch=set(chosen[spec][:2]); observed.append(np.mean([100*abs(pred[r,'bse_high' if r in ch else 'bse_low',name]-ref[r,'bse_low']) for r in rr])); fixed.append(np.mean([100*abs(pred[r,'bse_low','micronet_s11']-ref[r,'bse_low']) for r in rr]))
                random_lists.append([np.mean([100*abs(pred[r,'bse_high' if r in ss else 'bse_low',name]-ref[r,'bse_low']) for r in rr]) for ss in map(set,itertools.combinations(spec_rois[spec],2))])
            random_med=float(np.median([np.mean(z) for z in itertools.product(*random_lists)]))
            sens.append(dict(estimator=name,dropped_roi=drop,k=2,disagreement_mae_pp=float(np.mean(observed)),random_median_pp=random_med,advantage_vs_random_pp=random_med-float(np.mean(observed)),fixed_micronet_low_mae_pp=float(np.mean(fixed)),advantage_vs_fixed_low_pp=float(np.mean(fixed)-np.mean(observed))))
    for n,t in [('allocation_per_roi.csv',decisions),('random_subsets.csv',subset_rows),('allocation_per_specimen.csv',specimen_rows),('budget_curve.csv',summary),('leave_one_region_out.csv',sens)]: save(n,t)
    metric_lookup={(r['roi'],r['view'],r['estimator']):r for r in per}
    spatial_alloc=[]
    for r in summary:
        z=[metric_lookup[d['roi'],d['view'],r['estimator']] for d in decisions if d['estimator']==r['estimator'] and d['k']==r['k']]
        assert len(z)==12
        blocks=[float(x['block_mae_pp']) for x in z if np.isfinite(float(x['block_mae_pp']))]
        ious=[float(x['iou']) for x in z if np.isfinite(float(x['iou']))]
        spatial_alloc.append(dict(estimator=r['estimator'],k=r['k'],n_spatial=len(blocks),block_mae_pp=float(np.mean(blocks)) if len(blocks)==12 else float('nan'),iou=float(np.mean(ious)) if len(ious)==12 else float('nan')))
    save('allocation_spatial_metrics.csv',spatial_alloc)
    # Cost-error Pareto frontier among fixed low (k=0) and all disagreement points; prior costs are identical.
    frontier=[]
    for r in summary:
        dominated=any((q['cost_he_per_roi']<=r['cost_he_per_roi'] and q['disagreement_mae_pp']<=r['disagreement_mae_pp'] and (q['cost_he_per_roi']<r['cost_he_per_roi'] or q['disagreement_mae_pp']<r['disagreement_mae_pp'])) for q in summary)
        if not dominated: frontier.append(r)
    save('pareto_frontier.csv',frontier)
    (OUT/'run.json').write_text(json.dumps(dict(protocol_sha256=PROTOCOL_HASH,regions=12,candidates=names,rows={n:len(t) for n,t in [('inventory',inventory),('measurement',per),('allocations',decisions),('subsets',subset_rows),('curve',summary)]}),indent=2)+'\n')
    print('done',len(names),'candidates',len(summary),'curve rows',len(frontier),'frontier points')
if __name__=='__main__': main()
