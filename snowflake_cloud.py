"""Snowflake SQL dataset storage only; credentials stay in the launcher process."""
import os, re, json, csv, time, uuid
from pathlib import Path
from urllib import request, error, parse

ROOT=Path(__file__).resolve().parent
KEYS=('SNOWFLAKE_ACCOUNT','SNOWFLAKE_PAT','SNOWFLAKE_DATABASE','SNOWFLAKE_SCHEMA','SNOWFLAKE_WAREHOUSE','SNOWFLAKE_ROLE')
def load_env():
    values={}
    f=ROOT/'.env'
    if f.exists():
        for line in f.read_text(encoding='utf-8-sig').splitlines():
            if '=' in line and not line.lstrip().startswith('#'):
                k,v=line.split('=',1)
                if k.strip() in KEYS: values[k.strip()]=v.strip().strip('"').strip("'")
    return {k:os.environ.get(k,values.get(k,'')) for k in KEYS}

class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

SQL_CALLS=0
class Cloud:
    def __init__(self):
        self.env=load_env()
        acct=self.env['SNOWFLAKE_ACCOUNT'].strip().lower()
        acct=acct.removeprefix('https://').removesuffix('/').removesuffix('.snowflakecomputing.com')
        self.token=self.env['SNOWFLAKE_PAT']
        self.ready=bool(acct and self.token)
        if acct and not re.fullmatch(r'[a-z0-9][a-z0-9.-]{0,150}',acct): raise ValueError('Invalid Snowflake account identifier.')
        self.host='https://'+acct+'.snowflakecomputing.com'
        self.db=self.identifier('SNOWFLAKE_DATABASE','KIDNEYSCOPE')
        self.schema=self.identifier('SNOWFLAKE_SCHEMA','PUBLIC')
        self.warehouse=self.identifier('SNOWFLAKE_WAREHOUSE','KIDNEYSCOPE_WH')
        self.role=self.identifier('SNOWFLAKE_ROLE','')
    def identifier(self,k,default):
        value=(self.env[k] or default).upper()
        if value and not re.fullmatch(r'[A-Z_][A-Z0-9_]{0,100}',value): raise ValueError('Invalid Snowflake identifier in '+k)
        return value
    def call(self,path,payload=None,timeout=55):
        if not self.ready: raise ValueError('Configure .env with your Snowflake account identifier and PAT, then retry.')
        if not path.startswith('/api/v2/statements'): raise ValueError('Invalid Snowflake API path.')
        req=request.Request(self.host+path,data=None if payload is None else json.dumps(payload,allow_nan=False).encode(),headers={
            'Authorization':'Bearer '+self.token,'X-Snowflake-Authorization-Token-Type':'PROGRAMMATIC_ACCESS_TOKEN',
            'Content-Type':'application/json','Accept':'application/json','User-Agent':'KidneyScope/2.0'})
        try:
            with request.build_opener(NoRedirect()).open(req,timeout=timeout) as res:
                return res.status,json.loads(res.read(2_000_000))
        except error.HTTPError as e:
            # Never return remote error text, which may include source records or credentials.
            try:
                detail=json.loads(e.read(16384))
                code=str(detail.get('code',''))
                if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}',code): code=''
            except Exception: code=''
            hints={401:'PAT/account rejected. Check the token belongs to this account, expiry and network policy.',403:'Token role does not have access, or network policy blocks access. Ask your organizer/admin.',404:'Check account URL, required database or table.',422:'SQL failed. Check Query History in Snowsight; create the required database/tables first.',429:'Rate limit or account quota. Wait and try again.'}
            raise ValueError(f'Snowflake HTTP {e.code}'+(f' (code {code})' if code else '')+'. '+hints.get(e.code,'Check account credits and permissions.')) from None
        except (error.URLError,TimeoutError):
            raise ValueError('Snowflake is unreachable or timed out. Check network and account address.') from None
    def sql(self,statement,bindings=(),context=True):
        global SQL_CALLS
        p={'statement':statement,'timeout':30}
        if context: p.update(database=self.db,schema=self.schema,warehouse=self.warehouse)
        if self.role: p['role']=self.role
        if bindings: p['bindings']={str(i+1):{'type':'TEXT','value':str(v)} for i,v in enumerate(bindings)}
        SQL_CALLS+=1
        status,res=self.call('/api/v2/statements?requestId='+str(uuid.uuid4()),p)
        end=time.monotonic()+35
        while status==202 and time.monotonic()<end:
            handle=res.get('statementHandle','')
            if not re.fullmatch(r'[a-zA-Z0-9-]{1,100}',handle): raise ValueError('Snowflake returned invalid query handle.')
            time.sleep(1)
            status,res=self.call('/api/v2/statements/'+handle,timeout=12)
        if status==202: raise ValueError('Snowflake query still running. Check Snowsight Query History.')
        if status!=200: raise ValueError('Snowflake query did not complete.')
        columns=[x['name'] for x in res.get('resultSetMetaData',{}).get('rowType',[])]
        return dict(columns=columns,rows=res.get('data',[]),handle=res.get('statementHandle',''))

    def store_dataset(self):
        ns=self.db+'.'+self.schema
        for statement in (
            f'CREATE DATABASE IF NOT EXISTS {self.db}',
            f'CREATE SCHEMA IF NOT EXISTS {ns}',
            f"CREATE WAREHOUSE IF NOT EXISTS {self.warehouse} WAREHOUSE_SIZE='XSMALL' AUTO_SUSPEND=60 AUTO_RESUME=TRUE INITIALLY_SUSPENDED=TRUE",
            f'CREATE TABLE IF NOT EXISTS {ns}.KS_DEMO_ROWS (ROW_NO NUMBER NOT NULL, PAYLOAD VARIANT)'
        ):
            self.sql(statement,context=False)
        with (ROOT/'data.csv').open(encoding='utf-8-sig') as f:
            rows=[{k:(v.strip().lower() if v and v.strip() not in ('?','') else None) for k,v in r.items() if k!='id'} for r in csv.DictReader(f)]
        payload=[{'row_no':i+1,'data':r} for i,r in enumerate(rows)]
        # Store the fixed original classroom CSV. No uploads, user inputs or prediction records.
        self.sql('''MERGE INTO KS_DEMO_ROWS t USING
            (SELECT VALUE:row_no::INT AS row_no, VALUE:data AS payload
             FROM TABLE(FLATTEN(INPUT => PARSE_JSON(?)))) s
            ON t.row_no=s.row_no WHEN MATCHED THEN UPDATE SET payload=s.payload
            WHEN NOT MATCHED THEN INSERT (row_no,payload) VALUES (s.row_no,s.payload)''',[json.dumps(payload)])
        result=self.sql('SELECT COUNT(DISTINCT ROW_NO) AS STORED_ROWS FROM KS_DEMO_ROWS WHERE ROW_NO BETWEEN 1 AND '+str(len(rows)))
        if int(result['rows'][0][0])!=len(rows):raise ValueError('Stored row count could not be confirmed.')
        return len(rows)
