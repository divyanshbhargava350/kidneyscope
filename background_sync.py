"""One optional startup import; never called from the dashboard."""
import threading
from snowflake_cloud import Cloud
def upload(cloud):
    try:
        count=cloud.store_dataset()
        print(f'[Dataset storage] Confirmed {count} classroom rows in {cloud.db}.{cloud.schema}.KS_DEMO_ROWS.',flush=True)
    except Exception as e:
        print(f'[Dataset storage] Not confirmed: {type(e).__name__}: {str(e)[:220]}. Local dashboard works independently.',flush=True)
def startup():
    try:
        cloud=Cloud()
        if cloud.ready and input('Store bundled classroom dataset in your account (may use credits)? [y/N]: ').strip().lower()=='y':
            threading.Thread(target=upload,args=(cloud,),daemon=True).start()
    except (ValueError,EOFError) as e:
        print('[Dataset storage] Configuration not completed; dashboard remains local.',flush=True)
