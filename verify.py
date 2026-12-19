"""Check the packaged pipeline against the Python application."""
import app, joblib, tempfile, json
import numpy as np
from pathlib import Path
import pandas as pd
d=app.base
m=joblib.load(app.root/'KidneyScope.joblib')['pipeline']
X=pd.DataFrame(d['rows'],columns=d['names'])
np.testing.assert_allclose(m.predict_proba(X)[:,1],d['probabilities'])
np.testing.assert_array_equal(m.predict(X),d['labels'])
with tempfile.TemporaryDirectory() as tmp:
    app.db=Path(tmp)/'check.sqlite'
    for i,x in enumerate(d['rows']):
        r=app.handle('/predict',dict(x=x,idx=i,alias='Test',version=d['version'],source='Test'))[0]
        assert abs(r['p']-d['probabilities'][i])<1e-10
print('All 80 test predictions agree. No demo history changed.')
