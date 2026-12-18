import csv, inspect, math, sys, tempfile, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mic319.replay import read_csv,replay,select_upgrades,verify_against_archived
from mic319.plot import create_svg

class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pred={(r['roi'],r['view'],r['estimator']):float(r['pred_fraction']) for r in read_csv(ROOT/'inputs/predictions.csv')}
        cls.refs={r['roi']:float(r['reference_fraction']) for r in read_csv(ROOT/'inputs/references.csv')}
        cls.rank=read_csv(ROOT/'inputs/ranking.csv')

    def test_grouped_split_and_inventory(self):
        folds=read_csv(ROOT/'inputs/folds.csv')
        self.assertEqual(len(folds),18)
        for r in folds:
            train=set(r['train_specimens'].split('|'))
            self.assertEqual(len(train),2)
            self.assertNotIn(r['held_out_specimen'],train)
        self.assertEqual(len(self.refs),12)
        self.assertEqual(len(self.pred),480)

    def test_ranking_only_low_view_scores_and_ties(self):
        self.assertEqual(list(inspect.signature(select_upgrades).parameters),['ranking_rows','k'])
        self.assertEqual(set(self.rank[0]),{'roi','specimen','ensemble_uncertainty','official_gate'})
        synthetic=[]
        for spec in ('AsCast','Q980_0h_WC','Q980_9h_AC'):
            for roi in ('b','a','d','c'):
                synthetic.append(dict(specimen=spec,roi=f'{spec}_{roi}',ensemble_uncertainty='1.0',reference_fraction='0.99',high_view='0.0'))
        chosen=select_upgrades(synthetic,2)
        self.assertEqual(chosen['AsCast'],('AsCast_a','AsCast_b'))
        for r in synthetic:r['reference_fraction']='0.01';r['high_view']='1.0'
        self.assertEqual(chosen,select_upgrades(synthetic,2))

    def test_fusion_fraction_definitions(self):
        weights=read_csv(ROOT/'results/fusion/training_only_weights.csv')
        for roi in self.refs:
            specimen=next(r['specimen'] for r in self.rank if r['roi']==roi)
            for view in ('bse_low','bse_high'):
                f=lambda model:self.pred[roi,view,model]
                four=[f(x) for x in ('compact','random_s11','micronet_s11','rf')]
                self.assertAlmostEqual(f('A_equal_fraction'),sum(four)/4,places=10)
                self.assertAlmostEqual(f('B_median_fraction'),(sorted(four)[1]+sorted(four)[2])/2,places=10)
                for group,model,method,values in [('four','C_weighted_fraction','inv',four),('four','D_stacked_fraction','stack',four)]:
                    ww=sorted((r for r in weights if r['outer']==specimen and r['view']==view and r['group']==group and r['method']==method),key=lambda r:int(r['component']))
                    self.assertEqual(len(ww),4)
                    self.assertAlmostEqual(sum(float(r['weight']) for r in ww),1,places=10)
                    self.assertAlmostEqual(f(model),sum(float(w['weight'])*v for w,v in zip(ww,values)),places=9)
            self.assertAlmostEqual(self.pred[roi,'bse_low','E_acquisition_experts'],self.pred[roi,'bse_low','micronet_s11'])
            self.assertAlmostEqual(self.pred[roi,'bse_high','E_acquisition_experts'],self.pred[roi,'bse_high','random_s11'])
            low=self.pred[roi,'bse_low','micronet_s11'];high=self.pred[roi,'bse_high','random_s11']
            self.assertAlmostEqual(self.pred[roi,'bse_high','F_equal_view_fraction'],(low+high)/2,places=10)
            pair=sorted((r for r in weights if r['outer']==specimen and r['view']=='low_micro_plus_high_random' and r['group']=='two' and r['method']=='inv'),key=lambda r:int(r['component']))
            self.assertEqual(len(pair),2)
            self.assertAlmostEqual(self.pred[roi,'bse_high','G_weighted_view_fraction'],float(pair[0]['weight'])*low+float(pair[1]['weight'])*high,places=9)

    def test_replay_exact_random_cost_and_reference_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            dest=Path(temporary)
            counts=replay(ROOT,dest)
            self.assertEqual(counts,{'models':20,'regions':12,'curve_rows':100,'decisions':1200,'subsets':960})
            self.assertEqual(verify_against_archived(ROOT,dest),2560)
            curve={(r['estimator'],int(r['k'])):r for r in read_csv(dest/'budget_curve.csv')}
            for model in {k[0] for k in curve}:
                self.assertEqual([int(curve[model,k]['random_n']) for k in range(5)],[1,64,216,64,1])
                for k in range(5):self.assertAlmostEqual(float(curve[model,k]['cost_he_per_roi']),.04+.25*k)
            checks=[('micronet_s11',0,6.64,.5),('E_acquisition_experts',1,5.51,7/12),
                    ('B_median_pixel',2,5.28,7/12),('micronet_s11',2,6.00,8/12)]
            for model,k,mae,coverage in checks:
                self.assertAlmostEqual(float(curve[model,k]['disagreement_mae_pp']),mae,delta=.005)
                self.assertAlmostEqual(float(curve[model,k]['tolerance_5pp']),coverage,places=10)
            self.assertAlmostEqual(float(curve['E_acquisition_experts',1]['random_median_pp']),6.68,delta=.005)
            self.assertAlmostEqual(float(curve['B_median_pixel',2]['random_median_pp']),7.54,delta=.005)
            self.assertAlmostEqual(float(curve['micronet_ensemble',2]['disagreement_mae_pp']),6.90,delta=.005)
            self.assertAlmostEqual(float(curve['micronet_ensemble',3]['disagreement_mae_pp']),6.51,delta=.005)
            self.assertAlmostEqual(float(curve['random_s11',4]['disagreement_mae_pp']),6.58,delta=.005)
            decisions=read_csv(dest/'allocation_per_roi.csv')
            for model in {r['estimator'] for r in decisions}:
                for spec in ('AsCast','Q980_0h_WC','Q980_9h_AC'):
                    for k in range(5):
                        rr=[r for r in decisions if r['estimator']==model and r['specimen']==spec and int(r['k'])==k]
                        self.assertEqual(len(rr),4);self.assertEqual(sum(int(r['upgraded']) for r in rr),k)
            create_svg(dest/'budget_curve.csv',dest/'cost_error.svg')
            self.assertIn('Frozen ranking', (dest/'cost_error.svg').read_text())

    def test_spatial_and_gate_outputs(self):
        spatial={(r['estimator'],int(r['k'])):r for r in read_csv(ROOT/'results/fusion/allocation_spatial_metrics.csv')}
        r=spatial['B_median_pixel',2]
        self.assertEqual(int(r['n_spatial']),12)
        self.assertAlmostEqual(float(r['block_mae_pp']),6.67,delta=.005)
        self.assertAlmostEqual(float(r['iou']),.77,delta=.005)
        accepted=[r for r in self.rank if float(r['official_gate'])<=5]
        self.assertEqual(len(accepted),1)
        curve={(r['estimator'],int(r['k'])):r for r in read_csv(ROOT/'results/fusion/budget_curve.csv')}
        for key in [('B_median_pixel',2),('E_acquisition_experts',1)]:
            self.assertEqual(int(curve[key]['accepted_count']),1)
            self.assertEqual(int(curve[key]['incorrect_acceptance_count']),1)

    def test_public_figures_and_paths(self):
        for relative in ('figures/fusion/cost_error_curves.png','figures/fusion/oracle_bounds.png','figures/literature/measurement_and_allocation.png'):
            self.assertEqual((ROOT/relative).read_bytes()[:8],b'\x89PNG\r\n\x1a\n')

if __name__=='__main__':unittest.main()
