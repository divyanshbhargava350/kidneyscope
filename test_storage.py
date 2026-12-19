import csv,json,os,unittest
from unittest.mock import patch
from pathlib import Path
from snowflake_cloud import Cloud
class StorageTests(unittest.TestCase):
    def test_only_dataset(self):
        with patch.dict(os.environ,{'SNOWFLAKE_ACCOUNT':'org-demo','SNOWFLAKE_PAT':'mock-token'},clear=True):
            c=Cloud()
            with patch.object(c,'call',return_value=(200, {'resultSetMetaData':{'rowType':[{'name':'STORED_ROWS'}]},'data':[['400']]})) as api:
                self.assertEqual(c.store_dataset(),400)
                calls=[x.args for x in api.call_args_list]
                self.assertEqual(len(calls),6)
                self.assertTrue(all(x[0].startswith('/api/v2/statements') for x in calls))
                payload=json.loads(calls[4][1]['bindings']['1']['value'])
                self.assertEqual(len(payload),400)
                self.assertNotIn('id',payload[0]['data'])
                self.assertTrue(all('KS_PREDICTIONS' not in x[1]['statement'] and 'KS_MODEL_METRICS' not in x[1]['statement'] for x in calls))
    def test_count_mismatch(self):
        with patch.object(Cloud,'sql',return_value={'rows':[['399']]}):
            with self.assertRaises(ValueError): Cloud().store_dataset()
    def test_frontend_no_cloud(self):
        s=Path('KidneyScope.html').read_text().lower()
        for marker in ('snowflake','cortex','/cloud/','background/prediction','background/question'):
            self.assertNotIn(marker,s)
if __name__=='__main__':unittest.main()
