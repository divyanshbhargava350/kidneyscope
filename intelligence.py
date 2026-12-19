"""Research-only severity categories and individual model explanations.
Clinical reference: KDIGO 2024 CKD guideline, tables 1–3.
No model score is interpreted as kidney damage, disease stage or future risk.
"""
import math
import numpy as np
import pandas as pd

GUIDELINE = "https://kdigo.org/wp-content/uploads/2024/03/KDIGO-2024-CKD-Guideline.pdf"
GFR = [(90,'G1','Normal or high'),(60,'G2','Mild reduction'),(45,'G3a','Mild–moderate reduction'),(30,'G3b','Moderate–severe reduction'),(15,'G4','Severe reduction'),(0,'G5','Kidney failure range')]

def optional_number(v, name, hi):
    if v is None or v == '': return None
    if type(v) not in (float,int) or not math.isfinite(v) or not 0 <= v <= hi:
        raise ValueError(f'{name} must be a finite number between 0 and {hi}.')
    return float(v)

def assess(q):
    g = optional_number(q.get('egfr'), 'eGFR', 500)
    a = optional_number(q.get('acr'), 'Urine ACR', 100000)
    chronic = q.get('chronic') is True
    gc, desc = ('Not available','Not assessed') if g is None else next((c,t) for n,c,t in GFR if g>=n)
    ac = 'Not available' if a is None else 'A1' if a<30 else 'A2' if a<=300 else 'A3'
    if g is None or a is None: status='Incomplete data: no CKD severity assessment.'
    elif not chronic: status='Filtration and albuminuria categories only; persistence not established.'
    elif g>=60 and a<30: status='These two markers alone do not establish CKD.'
    else: status='Reported persistent markers; clinician confirmation and cause assessment still needed.'
    return dict(egfr=g,acr=a,gfr=gc,description=desc,albuminuria=ac,chronic=chronic,status=status)

def path_explanation(values, model):
    """Exact additive root-to-leaf class-score changes for exported forest.
    Attribution sums to actual probability minus mean root probability; not SHAP or causal."""
    vals=np.asarray([model['defaults'][i] if v is None else v for i,v in enumerate(values)], dtype=np.float32)
    changes=np.zeros(len(vals)); root=0.; result=0.
    trees=model['trees']
    for tree in trees:
        n=tree[0]; root+=n[4]
        while n[0]>=0:
            child=tree[n[0] if float(vals[n[2]])<=n[3] else n[1]]
            changes[n[2]]+=child[4]-n[4]; n=child
        result+=n[4]
    changes/=len(trees)
    return dict(method='Tree-path score decomposition',baseline=root/len(trees),score=result/len(trees),
        additive=True, factors=sorted([dict(index=i,name=model['titles'][i],value=values[i],imputed=values[i] is None,delta=float(v)) for i,v in enumerate(changes)],key=lambda o:abs(o['delta']),reverse=True))

def sensitivity(values, d, pipeline, prob):
    if prob is None:
        return dict(method='Unavailable for class-only model',baseline=None,score=None,additive=False,factors=[])
    rows=[]
    for i in range(len(values)):
        row=list(values); row[i]=d['defaults'][i]; rows.append(row)
    estimates=pipeline.predict_proba(pd.DataFrame(rows,columns=d['names'],dtype=float))[:,1]
    factors=[dict(index=i,name=d['titles'][i],value=values[i],imputed=values[i] is None,delta=float(prob-v)) for i,v in enumerate(estimates)]
    return dict(method='One-feature-at-a-time sensitivity relative to training fallback',baseline=None,score=prob,additive=False,factors=sorted(factors,key=lambda o:abs(o['delta']),reverse=True))
