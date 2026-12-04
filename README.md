# EV Battery Streamlit app

    pip install -r requirements.txt
    streamlit run app.py

- Real data: put B0005.mat, B0006.mat, B0007.mat, B0018.mat in a `data/` folder next to app.py,
  then run the app. The sidebar folder path defaults to `data`.
- battery_core.py holds all ML logic (from your notebooks); app.py is only the UI.