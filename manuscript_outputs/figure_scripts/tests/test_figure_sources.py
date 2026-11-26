"""Numerical and provenance invariants for new figure-level reimplementations."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import sys
import unittest
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'source_data'; OUT=BASE/'generated_figures'
sys.path.insert(0,str(BASE/'scripts'))
from extract_table_B import extract

class SourceIntegrityTests(unittest.TestCase):
    def test_A_D_archived_twelve_model_aggregates(self):
        df=pd.read_csv(DATA/'MODEL_COMPARISON_RESULTS.csv',dtype={'seed':'str'})
        self.assertEqual(len(df),12)
        self.assertEqual(df.family.value_counts().to_dict(),{
            'LogisticRegression':4,'RandomForest':4,'LGBM-Base':4})
        self.assertTrue((df.exact_legitimate_fp_budget_k==5895).all())
        self.assertTrue((df.eligible_entity_count==627).all())
        np.testing.assert_allclose(df.excess_repeat_fp_percentage_points.to_numpy(),
            (df.observed_repeat_fp_proportion-df.reference_expected_repeat_fp_proportion).to_numpy()*100,atol=1e-9)
        rf=df[df.family=='RandomForest'].set_index('seed')
        self.assertEqual(int(rf.loc['101','repeated_fp_entity_count']),23)
        self.assertEqual(int(rf.loc['202','repeated_fp_entity_count']),28)
        self.assertAlmostEqual(float(rf.loc['101','excess_repeat_fp_percentage_points']),.7550239234,places=7)
        self.assertAlmostEqual(float(rf.loc['202','excess_repeat_fp_percentage_points']),1.47862759,places=5)
        lr=df[df.family=='LogisticRegression']
        self.assertEqual(len(set(lr.observed_repeat_fp_proportion.round(12))),1)

    def test_B_all_20_values_extracted_from_real_manuscript_table(self):
        rows=extract((DATA/'validation_results.tex').read_text(encoding='utf8'))
        saved=pd.read_csv(DATA/'Figure_B_means_extracted_from_validation_table.csv')
        self.assertEqual(len(rows),20);self.assertEqual(len(saved),20)
        vals={(r['mechanism'],int(r['context_bins'])):float(r['mean_excess_proportion']) for r in rows}
        for r in saved.itertuples(index=False):
            self.assertAlmostEqual(r.mean_excess_proportion,vals[(r.mechanism,int(r.context_bins))],places=12)
        h1=saved[saved.mechanism=='H1 omitted context'].sort_values('context_bins')
        self.assertAlmostEqual(float(h1.iloc[0].mean_excess_proportion),.008974,places=6)
        self.assertAlmostEqual(float(h1.iloc[-1].mean_excess_proportion),.000258,places=6)

    def test_E_60_20_per_family_and_fixed_budget(self):
        df=pd.read_csv(DATA/'FDH_20_Seed_Postconfirmatory_Results.csv',dtype={'seed':'str'})
        self.assertEqual(len(df),60)
        self.assertEqual(df.groupby('family').size().to_dict(),{
            'LogisticRegression':20,'RandomForest':20,'LGBM-Base':20})
        self.assertTrue(df.k.eq(5895).all())
        self.assertTrue(df.eligible_entities.eq(627).all())
        self.assertEqual(df['seed'].nunique(),20)
        self.assertTrue(df.groupby('family')['seed'].nunique().eq(20).all())

    def test_historical_D_figure_sha_is_preserved(self):
        d=BASE/'historical_D_source'/'MODEL_COMPARISON_FIGURE.pdf'
        if not d.is_file():
            self.skipTest('Historical production PDF is not part of the figure-redraw distribution')
        expected='f2c36932e61f5a52ff603e327f16648b2c9933ba07b2801a92e7f9ed91270793'
        self.assertEqual(hashlib.sha256(d.read_bytes()).hexdigest(),expected)

    def test_all_5_figures_rendered_in_3_formats(self):
        names=['Figure_A_FDH_Observed_Reference','Figure_B_Context_Granularity_Compact',
               'Figure_C_Minimal_Audit_Workflow','Figure_D_FDH_RF_Model_Comparison',
               'Figure_E_FDH_20_Seed_Variability']
        for n in names:
            for ext in ['pdf','png','svg']:
                p=OUT/(n+'.'+ext)
                with self.subTest(file=str(p)):
                    self.assertTrue(p.exists());self.assertGreater(p.stat().st_size,800)
                    if ext=='pdf':self.assertTrue(p.read_bytes().startswith(b'%PDF'))
                    if ext=='png':self.assertTrue(p.read_bytes().startswith(b'\x89PNG'))
                    if ext=='svg':self.assertIn('<svg',p.read_text(encoding='utf8'))

    def test_no_private_input_data_bundled(self):
        dangerous=['fdh_confirmation.csv','.joblib','.pkl','.pickle']
        for p in BASE.rglob('*'):
            if p.is_file():self.assertFalse(any(p.name.lower().endswith(ext) for ext in dangerous),str(p))

if __name__=='__main__':unittest.main()
