"""Chronic Kidney Disease Prediction and Analysis with Machine Learning
CodeAvengers • MITS Gwalior • Educational classification of recorded labels
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','LOKY_MAX_CPU_COUNT'):
    os.environ[key]='1'
from pathlib import Path
import io, json, joblib, hashlib, csv
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
ROOT=Path(__file__).resolve().parent
names='age bp sg al su rbc pc pcc ba bgr bu sc sod pot hemo pcv wc rc htn dm cad appet pe ane'.split()
titles='Age (years)|Blood pressure (mmHg)|Specific gravity|Albumin grade|Sugar grade|Urine red cells|Pus cells|Pus cell clumps|Bacteria|Random glucose (mg/dL)|Blood urea (mg/dL)|Serum creatinine (mg/dL)|Sodium (mEq/L)|Potassium (mEq/L)|Hemoglobin (g/dL)|Packed cell volume|White cells (cells/mm³)|Red cells (million/mm³)|Hypertension|Diabetes mellitus|Coronary artery disease|Appetite|Pedal edema|Anemia'.split('|')
TITLES=dict(zip(names,titles))
KNOWN={c:['no','yes'] for c in ['htn','dm','cad','pe','ane']}
KNOWN.update(rbc=['normal','abnormal'],pc=['normal','abnormal'],pcc=['notpresent','present'],ba=['notpresent','present'],appet=['good','poor'])
# CLEAN
def clean(text):
    header=next(csv.reader(io.StringIO(text.lstrip('\ufeff'))),[])
    cols=[c.strip().lower() for c in header]
    if not 2<=len(cols)<=65 or len(cols)!=len(set(cols)) or any(not c or len(c)>60 for c in cols):
        raise ValueError('Use 2–65 distinct nonempty column names.')
    frame=pd.read_csv(io.StringIO(text),dtype=str,keep_default_na=False,index_col=False)
    if not 20<=len(frame)<=5000: raise ValueError('Use 20–5000 data rows.')
    frame.columns=cols
    for col in frame:
        frame[col]=frame[col].str.strip().str.lower().replace(['?','','nan','na','n/a','null'],np.nan)
    return frame

def prepare(frame,target,positive,columns):
    if target not in frame or target in columns or not columns or len(set(columns))!=len(columns):
        raise ValueError('Select one target and at least one different input.')
    if not set(columns).issubset(frame.columns): raise ValueError('Unknown input column.')
    labels=sorted(frame[target].dropna().unique())
    if len(labels)!=2 or positive not in labels or frame[target].isna().any():
        raise ValueError('Choose a complete target with two classes.')
    negative=next(c for c in labels if c!=positive)
    raw=frame[columns+[target]].drop_duplicates().reset_index(drop=True)
    if raw.duplicated(columns).any(): raise ValueError('Identical feature rows have conflicting labels.')
    y=raw[target].eq(positive).astype(int)
    if len(raw)<20 or y.value_counts().min()<8 or y.nunique()!=2:
        raise ValueError('Need 20 unique rows and 8 per class after duplicate removal.')
    X=raw[columns].copy()
    choices={}
    for k in X:
        vals=sorted(X[k].dropna().unique())
        if len(vals)<2: raise ValueError('Exclude empty or constant column '+k)
        num=pd.to_numeric(X[k],errors='coerce')
        if num.notna().sum()==X[k].notna().sum() and np.isfinite(num.dropna()).all():
            X[k]=num.astype(float)
        elif len(vals)==2:
            pair=KNOWN[k] if k in KNOWN and set(vals)==set(KNOWN[k]) else vals
            choices[k]=pair
            X[k]=X[k].map(dict(zip(pair,[0,1]))).astype(float)
        else: raise ValueError(k+' must be numeric or binary. Check spelling or exclude it.')
    if X.isna().all(axis=1).any(): raise ValueError('Remove rows with no measurements.')
    return X,y,choices,[negative,positive],raw
# MODELS
candidates={
 'Logistic regression':(LogisticRegression(max_iter=2000),True),
 'Decision tree':(DecisionTreeClassifier(random_state=42),False),
 'Random forest':(RandomForestClassifier(n_estimators=150,random_state=42),False),
 'K-nearest neighbors':(KNeighborsClassifier(),True),
 'Support vector machine':(SVC(random_state=42),True),
 'Gaussian naive Bayes':(GaussianNB(),False),
 'Linear discriminant analysis':(LinearDiscriminantAnalysis(),False),
 'Extra trees':(ExtraTreesClassifier(n_estimators=150,random_state=42),False),
 'Gradient boosting':(GradientBoostingClassifier(random_state=42),False),
 'AdaBoost':(AdaBoostClassifier(random_state=42),False)}
# SELECT
def evaluate(X,y,choices):
    train,test,a,b=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    categorical=list(choices)+[c for c in ['sg','al','su'] if c in X and c not in choices]
    numeric=[c for c in X if c not in categorical]
    order=numeric+categorical
    from sklearn.base import clone
    def pipeline(estimator,scale):
        prep=ColumnTransformer([('numeric',SimpleImputer(strategy='median',keep_empty_features=True),numeric),
                                ('categorical',SimpleImputer(strategy='most_frequent',keep_empty_features=True),categorical)])
        return make_pipeline(prep,StandardScaler() if scale else 'passthrough',clone(estimator))
    folds=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    models={k:pipeline(*args) for k,args in candidates.items()}
    cv={}
    for name,model in models.items():
        out=cross_validate(model,train,a,cv=folds,scoring=['accuracy','recall','f1'],error_score='raise')
        cv[name]=[100*out['test_'+metric].mean() for metric in ['f1','recall','accuracy']]
    winner=max(cv,key=lambda k:tuple(np.round(cv[k],8)))
    scores={}
    for name,model in models.items():
        pred=model.fit(train,a).predict(test)
        scores[name]=[100*f(b,pred,**({} if f==accuracy_score else {'zero_division':0})) for f in (accuracy_score,precision_score,recall_score,f1_score)]
    final=models[winner]
    cm=confusion_matrix(b,final.predict(test))
    return winner,final,cv,scores,cm,train,test,order
# PACKAGE
def build(text,target='classification',positive='ckd',columns=None,export=False):
    frame=clean(text)
    if columns is None: columns=[c for c in frame if c not in ('id',target)]
    X,y,choices,labels,raw=prepare(frame,target,positive,columns)
    winner,final,cv,scores,cm,train,test,order=evaluate(X,y,choices)
    if list(labels)==['notckd','ckd']: labels=['Non-CKD','CKD']
    ix=[y.loc[test.index][lambda s:s==i].index[0] for i in (0,1)]
    ix+=test.index.difference(ix,sort=False).tolist()
    demo=test.loc[ix]
    defaults=pd.Series(final[0].transform(train.iloc[:1]*np.nan)[0],index=order).reindex(X.columns)
    options={**choices,**{k:sorted(X[k].dropna().unique().tolist()) for k in ['sg','al','su'] if k in X and k not in choices}}
    meta=dict(names=columns,titles=[TITLES.get(k,k) for k in X],choices=choices,options=options,defaults=defaults.tolist(),
              rows=json.loads(demo.to_json(orient='values')),labels=y.loc[ix].tolist(),classes=labels,
              limits=[X.min().tolist(),X.max().tolist()],scores=scores,cv=cv,cm=cm.tolist(),winner=winner,
              count=len(X),counts=y.value_counts().sort_index().tolist(),target=target,
              version=hashlib.sha256((text+str(columns)+target+positive).encode()).hexdigest()[:10],
              missing=X.isna().sum().tolist(),removed=len(frame)-len(X))
    meta["probabilities"]=final.predict_proba(demo)[:,1].tolist() if hasattr(final,"predict_proba") else None
    if export:
        assert winner=='Extra trees'
        joblib.dump(dict(pipeline=final,choices=choices,columns=columns,classes=labels),ROOT/'KidneyScope.joblib',compress=3)
        raw.loc[ix[:6],columns].to_csv(ROOT/'Demo_Samples.csv',index=False)
        trees=[]
        for tree in final[-1].estimators_:
            t=tree.tree_
            j=[X.columns.get_loc(order[i]) if i>=0 else -1 for i in t.feature]
            trees.append(list(zip(t.children_left.tolist(),t.children_right.tolist(),j,t.threshold.tolist(),
                                  (t.value[:,0,1]/t.value[:,0,:].sum(axis=1)).tolist())))
        payload=json.dumps(dict(meta,trees=trees),allow_nan=False,separators=(',',':'))
        (ROOT/'model.json').write_text(payload)
        if (ROOT/'template.html').exists():
            (ROOT/'KidneyScope.html').write_text((ROOT/'template.html').read_text(encoding='utf8').replace('__DATA__',payload),encoding='utf8')
    return meta,final

if __name__=='__main__':
    d,_=build((ROOT/'data.csv').read_text(encoding='utf-8-sig'),export=True)
    print(d['winner'],d['cm'],d['cv'],sum(d['missing']),d['removed'])
