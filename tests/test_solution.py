from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import pytest
from car_features import first_number,parse_cars,car_pipeline,NUMERIC
from sklearn.linear_model import Ridge
BASE=Path(__file__).resolve().parents[1]
@pytest.mark.parametrize('value,expected',[('23.4 kmpl',23.4),('1248 CC',1248),('74 bhp',74),('1,200 CC',1200),(-3,-3)])
def test_numbers(value,expected):
    assert first_number(value)==expected

def test_missing():
    assert np.isnan(first_number(' bhp'))
    assert np.isnan(first_number(np.nan))

def test_model():
    with (BASE/'car_price_model.pickle').open('rb') as f:model=pickle.load(f)['model']
    frame=pd.read_csv(BASE/'example_input.csv');pred=model.predict(frame)
    assert np.isfinite(pred).all() and len(pred)==len(frame)
    np.testing.assert_allclose(pickle.loads(pickle.dumps(model)).predict(frame),pred)
    np.testing.assert_allclose(model.predict(frame.iloc[:1]),pred[:1])
    frame=frame.iloc[:1].copy();frame['fuel']='UnseenFuel';frame['mileage']=np.nan
    assert np.isfinite(model.predict(frame)).all()
    names=model.named_steps['preprocess'].get_feature_names_out()
    assert not any('name' in n or 'brand' in n or 'torque' in n for n in names)
    assert 'num__seats' not in names

def test_imputer_train_only():
    frame=pd.read_csv(BASE/'example_input.csv').iloc[:6].copy()
    frame['mileage']=['10 kmpl','20 kmpl',None,'40 kmpl','999 kmpl','999 kmpl']
    pipe=car_pipeline(Ridge()).fit(frame.iloc[:4],np.array([100,200,300,400]))
    imp=pipe.named_steps['preprocess'].named_transformers_['num']['impute']
    assert imp.statistics_[NUMERIC.index('mileage')]==20
    before=imp.statistics_.copy();pipe.predict(frame.iloc[4:]);np.testing.assert_allclose(before,imp.statistics_)

def test_app_manual_and_csv_mode():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(BASE/'app.py'),default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert any(m.label=='Прогноз, INR' for m in app.metric)
    app.radio[0].set_value('CSV-файл').run()
    assert not app.exception
