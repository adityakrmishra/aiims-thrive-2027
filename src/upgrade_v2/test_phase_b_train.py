"""Offline paid boundary tests. No real SDK requests or state writes."""
import unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace as N
import phase_b_train as t


class Guard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=t.preflight()

    def setUp(self):
        self.s=dict(self.plan,runs={})
        self.k=t.SELECTED[0]
        self.client=Mock()
        self.client.datasets.list.__name__='list'
        self.client.datasets.get_status.__name__='get_status'
        self.client.autoscientist.list.__name__='list'
        self.client.datasets.list.return_value=N(datasets=[])
        self.client.datasets.upload_file.return_value=N(dataset_id='test')
        self.client.datasets.get_status.return_value=N(status='succeeded',row_count=14209)
        self.client.autoscientist.list.return_value=N(runs=[])
        self.client.autoscientist.create.return_value=N(id='example',dataset_id='test',status='running',iterations_completed=0)
        for name in ('save','log'):
            p=patch.object(t,name)
            p.start()
            self.addCleanup(p.stop)

    def test_selection(self):
        t.validate_selection(t.SELECTED)
        for batch in ([],t.SELECTED[:-1],list(t.SELECTED)+['causal_evidence_verified']):
            with self.assertRaises(ValueError): t.validate_selection(batch)
        with self.assertRaises(ValueError):t.submit(self.s,'causal_evidence_verified',self.client)
        self.client.datasets.upload_file.assert_not_called()

    def test_duplicate(self):
        t.submit(self.s,self.k,self.client)
        with self.assertRaises(ValueError):t.submit(self.s,self.k,self.client)
        self.client.autoscientist.create.assert_called_once()
        self.assertEqual(self.s['runs'][self.k]['experiment_id'],'example')

    def test_ambiguous(self):
        self.client.autoscientist.create.side_effect=TimeoutError()
        with self.assertRaises(TimeoutError):t.submit(self.s,self.k,self.client)
        with self.assertRaises(ValueError):t.submit(self.s,self.k,self.client)
        self.client.autoscientist.create.assert_called_once()

    def test_bad_upload(self):
        self.client.datasets.get_status.return_value.row_count=10
        with self.assertRaises(ValueError):t.submit(self.s,self.k,self.client)
        self.client.autoscientist.create.assert_not_called()

    def test_remote_duplicate(self):
        self.client.autoscientist.list.return_value=N(runs=['prior'])
        with self.assertRaises(ValueError):t.submit(self.s,self.k,self.client)
        self.client.autoscientist.create.assert_not_called()

if __name__=='__main__':
    unittest.main()
