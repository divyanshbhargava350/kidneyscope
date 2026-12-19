KidneyScope — Dataset storage edition
1. Extract ZIP and open its folder in Terminal.
2. Run python3 launch.py (requires Python 3.9+, no pip packages).
3. Enter your Snowflake account and a NEW private PAT, then y to authorize
   upload of only the bundled classroom dataset (may use warehouse credits).
   On Mac, copy your new token and run python3 launch.py --clipboard instead.
   Blank account skips cloud storage. No Cortex model selection needed.
4. Dashboard opens immediately. Keep Terminal open until import finishes.
5. Verify import in Snowsight: SELECT COUNT(*) FROM KIDNEYSCOPE.PUBLIC.KS_DEMO_ROWS;
   Account permission/network failures are printed in Terminal only.
   Re-running the import updates the same row numbers rather than appending.
All dashboard analysis, predictions, sample comparisons, questions, CSV training
and history are local. No patient inputs, custom uploads, model metrics or
predictions are sent to Snowflake. No AI or Cortex API calls.
Open KidneyScope.html directly for fully offline dashboard, without cloud import.
Optional Python training: install requirements.txt then run python3 app.py.
Educational ML demo only; no clinical diagnosis or medical decision making.
