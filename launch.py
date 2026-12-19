"""Standard-library bridge for browser ML + Snowflake. Python 3.9+."""
import threading, webbrowser, getpass, os, sys, subprocess
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from snowflake_cloud import load_env
import background_sync
root=Path(__file__).resolve().parent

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
        self.reply(page,'text/html')

if __name__=='__main__':
    conf=load_env()
    print("KidneyScope | Local dashboard + optional dataset storage")
    print("Enter credentials only here. Blank account opens local mode. No .env file required.")
    if not conf['SNOWFLAKE_ACCOUNT']:
        os.environ['SNOWFLAKE_ACCOUNT']=input('Snowflake account (org-account or account hostname): ').strip()
    if '--clipboard' in sys.argv and load_env()['SNOWFLAKE_ACCOUNT']:
        try:
            copied=subprocess.check_output(['pbpaste'],text=True).strip()
            if len(copied)<20 or any(c.isspace() for c in copied):raise ValueError('not a token')
            os.environ['SNOWFLAKE_PAT']=copied
            print('Copied token loaded into this session. It will not be displayed.')
        except (OSError,ValueError,subprocess.CalledProcessError):
            print('Clipboard did not contain a token. Use the hidden prompt.')
            os.environ['SNOWFLAKE_PAT']=getpass.getpass('Snowflake PAT (hidden): ').strip()
    elif load_env()['SNOWFLAKE_ACCOUNT'] and not conf['SNOWFLAKE_PAT']:
        os.environ['SNOWFLAKE_PAT']=getpass.getpass('Snowflake PAT (hidden, session only): ').strip()
    background_sync.startup()
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as http:
        http.origin='http://127.0.0.1:'+str(http.server_port)
        print('Open',http.origin,'in your browser. Keep this window open. Ctrl+C to exit.')
        threading.Timer(.5,webbrowser.open,args=[http.origin]).start()
        try: http.serve_forever()
        except KeyboardInterrupt: pass
