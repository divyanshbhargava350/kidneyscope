"""Local Python inference and SQLite history. See requirements.txt."""
import json, sqlite3, struct, webbrowser, secrets, math, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from datetime import datetime

root = Path(__file__).resolve().parent
import train
import intelligence
import numpy as np
import pandas as pd
import warnings
from datetime import timezone
forest=json.loads((root/'model.json').read_text())
base={k:v for k,v in forest.items() if k!='trees'}
active=(base,None)
lock=threading.Lock()
db=root/'kidney_history.sqlite'
token=secrets.token_hex(24)
def handle(path,q):
    global active
    if path=='/preview':
        frame=train.clean(q['csv'])
        return dict(cols=list(frame),count=len(frame),missing=frame.isna().sum().tolist(),
                    sample=json.loads(frame.head(5).to_json(orient='values')),
                    targets={c:sorted(frame[c].unique().tolist()) for c in frame if frame[c].nunique()==2 and frame[c].notna().all()})
    if path=='/train':
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            result=train.build(q['csv'],q['target'],q['positive'],q['inputs'])
        json.dumps(result[0],allow_nan=False)
        active=result
        return active[0]
    if path=='/reset': active=(base,None)
    d,pipeline=active
    if path in ('/reset','/meta'):return d
    with sqlite3.connect(db) as con:
        con.execute('CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY,body TEXT)')
        if path=='/predict':
            if d['version']!=q['version']: raise ValueError('Dataset changed. Refresh this page.')
            x=q['x']
            if len(x)!=len(d['names']) or all(v is None for v in x):raise ValueError('Check inputs.')
            for i,v in enumerate(x):
                if v is None:continue
                if type(v) not in (float,int) or not d['limits'][0][i]<=v<=d['limits'][1][i]:raise ValueError('Input outside dataset range.')
            row=pd.DataFrame([x],columns=d['names'],dtype=float)
            if pipeline is None:
                import joblib
                pipeline=joblib.load(root/'KidneyScope.joblib')['pipeline']
                active=(d,pipeline)
            predicted=int(pipeline.predict(row)[0])
            prob=float(pipeline.predict_proba(row)[0,1]) if hasattr(pipeline,'predict_proba') else None
            if prob is not None and not math.isfinite(prob):raise ValueError('Invalid score. Check training data.')
            idx=q.get('idx')
            actual=d['classes'][d['labels'][idx]] if type(idx)==int and 0<=idx<len(d['rows']) and x==d['rows'][idx] else 'Unavailable'
            r=dict(id='KS-'+secrets.token_hex(4).upper(),alias=str(q['alias'])[:40],source=str(q['source'])[:60],
                   date=datetime.now().strftime('%d %b %Y, %H:%M:%S'),winner=d['winner'],titles=d['titles'],
                   x=x,choices=d['choices'],names=d['names'],version=d['version'],labels=d['classes'],
                   p=prob,c=predicted,truth=actual,condition=intelligence.assess(q.get('condition') or {}),
                   explanation=intelligence.path_explanation(x,forest) if d['version']==base['version'] else intelligence.sensitivity(x,d,pipeline,prob))
            con.execute('INSERT INTO history(body) VALUES (?)',(json.dumps(r),))
        elif path=='/clear':con.execute('DELETE FROM history')
        elif path!='/history':raise ValueError('Unknown action.')
        return [json.loads(r[0]) for r in con.execute('SELECT body FROM history ORDER BY id DESC LIMIT 200')]

class Handler(BaseHTTPRequestHandler):
    def reply(self,body,kind='application/json',code=200):
        raw=body.encode('utf8')
        self.send_response(code)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Content-Length',str(len(raw)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.headers.get('Host')!=self.server.origin[7:] or self.path!='/':
            return self.send_error(404)
        page=(root/'KidneyScope.html').read_text(encoding='utf8')
        self.reply(page.replace('LOCAL_TOKEN',token),'text/html')

    def do_POST(self):
        if self.headers.get('Origin')!=self.server.origin or self.headers.get('X-Session')!=token:
            return self.send_error(403)
        try:
            size=int(self.headers['Content-Length'])
            if not 0<size<8000000: raise ValueError('Request too large.')
            req=json.loads(self.rfile.read(size))
            with lock:
                result=handle(self.path,req)
            self.reply(json.dumps(result,allow_nan=False))
        except Exception as e:
            self.reply(json.dumps({'error':str(e)[:220] or 'Invalid data. Check the CSV.'}),code=400)

if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as http:
        http.origin='http://127.0.0.1:'+str(http.server_port)
        print('Open',http.origin,'in your browser. Keep this window open. Ctrl+C to exit.')
        threading.Timer(.5,webbrowser.open,args=[http.origin]).start()
        try: http.serve_forever()
        except KeyboardInterrupt: pass
