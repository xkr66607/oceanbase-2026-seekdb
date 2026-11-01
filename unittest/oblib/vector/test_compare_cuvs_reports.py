import copy
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('compare_cuvs_reports', ROOT / 'docs/gpu-vector-index-hipvs-cuvs/validation/compare_sql_results.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class CompareCuvsReportsTest(unittest.TestCase):
    def setUp(self):
        self.base = dict(protocol_version=1, base_sha256='a'*64, query_sha256='b'*64,
            id_mapping='row*17+103', library='cuvs', rows=250000, dim=128, nq=4096,
            build_including_first_query_seconds=30,
            top10=dict(qps=100, recall=.99, result_integrity=True),
            top100=dict(qps=100, recall=.98, result_integrity=True))
        self.candidate = copy.deepcopy(self.base)
    def test_exact_delta_and_throughput_boundaries(self):
        self.candidate['top10'].update(qps=90, recall=.985)
        self.candidate['top100'].update(qps=90, recall=.975)
        report = module.compare_reports(self.base, self.candidate, 'sift')
        self.assertTrue(report['quality_and_throughput_checks_pass'])
        self.assertIn('GPU path/profiler', report['unchecked'])
        self.candidate['top100']['recall'] -= .0001
        self.assertIn('recall@100_baseline_delta', module.compare_reports(self.base, self.candidate, 'sift')['issues'])
    def test_geometric_query_ratio(self):
        self.candidate['top10']['qps']=200
        self.candidate['top100']['qps']=50
        self.assertEqual(module.compare_reports(self.base, self.candidate, 'sift')['query_speedup'], 1)
    def test_different_inputs_and_cpu_are_rejected(self):
        self.candidate['base_sha256']='c'*64
        self.candidate['library']='vsag'
        self.assertFalse(module.compare_reports(self.base, self.candidate, 'sift')['quality_and_throughput_checks_pass'])
    def test_wrong_nq_and_duplicate_ids_are_rejected(self):
        self.candidate['nq']=1
        self.candidate['top100']['result_integrity']=False
        issues=module.compare_reports(self.base, self.candidate, 'sift')['issues']
        self.assertIn('non_formal_shape_or_query_count', issues)
        self.assertIn('result_integrity@100', issues)
    def test_second_dataset_absolute_minimum(self):
        self.base['dim']=self.candidate['dim']=256
        self.base['top100']['recall']=self.candidate['top100']['recall']=.849
        self.assertIn('recall@100_minimum', module.compare_reports(self.base, self.candidate, 'second')['issues'])
    def test_invalid_numeric_values_rejected(self):
        self.candidate['top10']['qps']=float('nan')
        with self.assertRaises(ValueError): module.compare_reports(self.base, self.candidate, 'sift')

if __name__=='__main__': unittest.main()
