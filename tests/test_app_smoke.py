from pathlib import Path
def test_streamlit_launch_without_model_or_key():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(Path(__file__).resolve().parents[1]/"app.py",default_timeout=20).run()
    assert len(app.exception)==0
    assert len(app.tabs)==4
