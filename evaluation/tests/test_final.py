"""Final evaluation safeguards, tested without final outcomes."""
import unittest
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from data.features import features
from data.prepare_final import build_final_frames, expected_sessions, validate_spy
from evaluation.final import frozen_baselines, score_predictions, verify_hashes, sha256


class FinalTests(unittest.TestCase):
    def synthetic(self):
        dates = pd.bdate_range('2025-01-01', '2025-12-31').union(expected_sessions())
        x = np.arange(len(dates))
        close = 100 + .03*x + np.sin(x/9)
        spy = pd.DataFrame(dict(open=close, high=close+1, low=close-1,
                                close=close, volume=100000+x%23*1000), index=dates)
        spy.index.name = 'date'
        vix = pd.Series(20., index=dates)
        protocol = {'feature_sets': {'7': list(features(spy)[1]),
                    '13': list(features(spy)[0]), '14': [*features(spy)[0], 'vix_close']}}
        return spy, vix, protocol

    def test_calendar_and_year_boundary(self):
        spy, vix, protocol = self.synthetic()
        frames, excluded = build_final_frames(spy, vix, protocol)
        f = frames['14']
        self.assertEqual(len(f), len(expected_sessions()))
        self.assertEqual(f.iloc[0].feature_date, pd.Timestamp('2025-12-31'))
        self.assertEqual(f.iloc[0].target_date, pd.Timestamp('2026-01-02'))
        self.assertEqual(f.iloc[-1].target_date, pd.Timestamp('2026-10-30'))
        self.assertEqual(excluded, [])
        self.assertNotIn(pd.Timestamp('2026-07-03'), expected_sessions())
        self.assertIn(pd.Timestamp('2026-10-12'), expected_sessions())
        self.assertTrue(np.allclose(f.target_bps, 10000*np.log(
            spy.loc[f.target_date, 'high'].to_numpy()/spy.loc[f.target_date, 'low'].to_numpy())))

    def test_missing_spy_session_cannot_be_bridged(self):
        spy, vix, protocol = self.synthetic()
        with self.assertRaisesRegex(ValueError, 'session coverage'):
            build_final_frames(spy.drop(pd.Timestamp('2026-03-04')), vix, protocol)

    def test_missing_vix_excluded_equally_without_forward_fill(self):
        spy, vix, protocol = self.synthetic()
        frames, excluded = build_final_frames(spy, vix.drop(pd.Timestamp('2026-03-04')), protocol)
        self.assertEqual(excluded, [{'feature_date':'2026-03-04', 'target_date':'2026-03-05'}])
        for f in frames.values():
            self.assertEqual(len(f), len(expected_sessions())-1)
            self.assertNotIn(pd.Timestamp('2026-03-05'), f.target_date.tolist())

    def test_future_prices_do_not_change_earlier_features(self):
        spy, vix, protocol = self.synthetic()
        before = features(spy)[0]
        altered = spy.copy()
        altered.loc[altered.index >= '2026-06-01', ['open','high','low','close']] *= 2
        after = features(altered)[0]
        pd.testing.assert_frame_equal(before.loc[:'2026-05-29'], after.loc[:'2026-05-29'])

    def test_invalid_ohlcv_rejected(self):
        spy, _, _ = self.synthetic()
        spy.iloc[0, spy.columns.get_loc('low')] = spy.iloc[0].high+1
        with self.assertRaises(ValueError): validate_spy(spy)

    def test_artifact_change_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'weights').write_bytes(b'frozen')
            hashes={'weights':sha256(root/'weights')}
            verify_hashes(root, hashes)
            (root/'weights').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'): verify_hashes(root, hashes)

    def test_success_requires_both_conditions_and_frozen_primary(self):
        dates=pd.bdate_range('2026-01-02', periods=60)
        rows=[]
        for model, fs, pred in [('baseline_mean5','none',110.),('mlp','14',109.8),('xgboost','14',100.)]:
            for d in dates: rows.append(dict(feature_date=d-pd.Timedelta(days=1),target_date=d,
                split='final',model=model,feature_set=fs,y_true=100.,y_pred=pred))
        rules={'bootstrap':dict(block_length=20,n_boot=2000,ci_level=.95,seed=441),
            'success_criterion':dict(min_rel_mae_improvement=.05,ci_upper_below=0.)}
        _, _, summary=score_predictions(pd.DataFrame(rows),'mlp','14','baseline_mean5',rules)
        self.assertFalse(summary['success'])
        self.assertTrue(summary['ci_upper_below_zero'])
        self.assertAlmostEqual(summary['primary_comparison']['rel_improvement'],.02)
        p=pd.DataFrame(rows)
        p.loc[p.model=='mlp','y_pred']=105.
        _,_,summary=score_predictions(p,'mlp','14','baseline_mean5',rules)
        self.assertTrue(summary['success'])
        p.loc[p.model=='mlp','y_pred']=110.
        _,_,summary=score_predictions(p,'mlp','14','baseline_mean5',rules)
        self.assertFalse(summary['ci_upper_below_zero'])
        self.assertFalse(summary['success'])

    def test_prediction_date_or_truth_mismatch_rejected(self):
        dates=pd.bdate_range('2026-01-02', periods=60)
        rows=[]
        for model,fs in [('baseline_mean5','none'),('mlp','14')]:
            for d in dates: rows.append(dict(target_date=d,model=model,feature_set=fs,y_true=100.,y_pred=101.))
        p=pd.DataFrame(rows)
        rules={'bootstrap':dict(block_length=20,n_boot=20,ci_level=.95,seed=441),
            'success_criterion':dict(min_rel_mae_improvement=.05,ci_upper_below=0.)}
        with self.assertRaises(ValueError): score_predictions(p.iloc[1:],'mlp','14','baseline_mean5',rules)
        p.loc[p.model=='mlp','y_true']=99.
        with self.assertRaises(ValueError): score_predictions(p,'mlp','14','baseline_mean5',rules)

    def test_frozen_baselines_reproduce_uploaded_forecasts(self):
        root=Path(__file__).resolve().parents[2]
        f=pd.read_csv(root/'data/features_14.csv')
        actual=frozen_baselines(f,root)
        expected=pd.read_csv(root/'results/predictions/baselines.csv')
        j=actual.merge(expected,on=['target_date','model'],suffixes=('_a','_b'),validate='one_to_one')
        self.assertEqual(len(j),len(expected))
        np.testing.assert_allclose(j.y_pred_a,j.y_pred_b,atol=1e-8,rtol=0)

    def test_all_frozen_models_score_synthetic_final_without_training(self):
        import json
        from training.predict import predict_from_manifest
        root=Path(__file__).resolve().parents[2]
        spy,vix,protocol=self.synthetic()
        frames,_=build_final_frames(spy,vix,protocol)
        with tempfile.TemporaryDirectory() as tmp:
            for fs,frame in frames.items(): frame.to_csv(Path(tmp)/f'features_{fs}.csv',index=False)
            models=predict_from_manifest(tmp,splits=['final'])
            self.assertEqual(len(models),12*len(expected_sessions()))
            self.assertTrue((models.y_pred>=0).all())
            refs=frozen_baselines(pd.read_csv(Path(tmp)/'features_14.csv'),root)
            rules=json.loads((root/'evaluation/rules.json').read_text())
            comp,pairs,summary=score_predictions(pd.concat([models,refs]),'mlp','14','baseline_mean5',rules)
            self.assertEqual(len(comp),20)
            self.assertEqual(sum(pairs.role=='primary'),1)
            self.assertEqual(summary['primary_comparison']['n'],len(expected_sessions()))


if __name__ == '__main__': unittest.main()
