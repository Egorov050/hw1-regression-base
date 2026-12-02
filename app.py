"""streamlit run app.py"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import sklearn.compose._column_transformer as _column_transformer
from car_features import RAW_COLUMNS, parse_cars

BASE=Path(__file__).resolve().parent
st.set_page_config(page_title='Цена автомобиля',page_icon='🚘',layout='wide')

@st.cache_resource
def load_model():
    # The model was saved with sklearn 1.6.1. Newer sklearn releases removed
    # this private list subclass, although it is still present in the pickle.
    if not hasattr(_column_transformer, '_RemainderColsList'):
        class _RemainderColsList(list):
            pass
        _column_transformer._RemainderColsList = _RemainderColsList
    with (BASE/'car_price_model.pickle').open('rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    frame=pd.read_csv(BASE/'data/cars_train.csv')
    return frame.drop_duplicates(subset=frame.columns.drop('selling_price'))

def validate_input(frame):
    missing=set(RAW_COLUMNS)-set(frame.columns)
    if missing:raise ValueError('Отсутствуют колонки: '+', '.join(sorted(missing)))
    if frame.empty:raise ValueError('CSV не содержит строк')
    if len(frame)>10000:raise ValueError('Максимум 10 000 автомобилей за один запрос')
    parsed=parse_cars(frame)
    for col in ['year','km_driven','engine','max_power','mileage','seats']:
        # Пропуски разрешены — их заполняет обученный imputer.
        invalid=parsed[col].notna() & ((parsed[col]<0)|~np.isfinite(parsed[col]))
        if invalid.any():raise ValueError(f'Недопустимые значения в {col}')
    if ((parsed.year.notna())&~parsed.year.between(1900,2026)).any():
        raise ValueError('Год должен быть в диапазоне 1900–2026')
    return frame[RAW_COLUMNS].copy()

def predict_frame(frame):
    frame=validate_input(frame)
    pred=load_model()['model'].predict(frame)
    if not np.isfinite(pred).all():raise ValueError('Модель вернула неконечные значения')
    result=frame.copy();result['predicted_price_INR']=pred
    return result

st.title('Оценка стоимости автомобиля')
st.caption('Учебная регрессия на объявлениях из Индии · цены в индийских рупиях (INR)')
if not (BASE/'car_price_model.pickle').exists():
    st.error('Нет обученной модели. Сначала выполните ноутбук сверху вниз.');st.stop()
bundle=load_model();raw=load_data()
st.info('Модель обучена на исторических данных с годами выпуска до 2020. Это учебная оценка, не актуальная рыночная котировка. Название и крутящий момент исключены по условию base-ДЗ. За пределами обучающего диапазона точность не проверена.')
tabs=st.tabs(['Прогноз','Данные и качество','Коэффициенты'])
with tabs[0]:
    mode=st.radio('Способ ввода',['Один автомобиль','CSV-файл'],horizontal=True)
    if mode=='Один автомобиль':
        with st.form('car'):
            a,b,c=st.columns(3)
            with a:
                year=st.number_input('Год выпуска',1990,2026,2017)
                km=st.number_input('Пробег, км',0,3000000,60000,1000)
                fuel=st.selectbox('Топливо',sorted(raw.fuel.unique()))
            with b:
                seller=st.selectbox('Продавец',sorted(raw.seller_type.unique()))
                transmission=st.selectbox('Коробка передач',sorted(raw.transmission.unique()))
                owner=st.selectbox('Владелец',sorted(raw.owner.unique()))
                mileage=st.number_input('Экономичность: км/л (для газа км/кг)',0.,100.,20.,0.1)
            with c:
                engine=st.number_input('Объём двигателя, см³',1,10000,1248)
                power=st.number_input('Мощность, bhp',1.,1500.,74.)
                seats=st.number_input('Число мест',1,30,5)
            submit=st.form_submit_button('Рассчитать стоимость',type='primary')
        if submit:
            frame=pd.DataFrame([dict(year=year,km_driven=km,fuel=fuel,seller_type=seller,
             transmission=transmission,owner=owner,mileage=mileage,engine=engine,max_power=power,seats=seats)])
            try:
                result=predict_frame(frame);price=result.predicted_price_INR.iloc[0]
                st.metric('Прогноз, INR',f'{price:,.0f}')
                if price<0:st.warning('Отрицательный прогноз — ограничение линейной модели; такую оценку использовать нельзя.')
                if year>2020:st.warning('Год новее обучающих данных. Прогноз является экстраполяцией.')
            except (ValueError,TypeError,IndexError) as e:st.error(str(e))
    else:
        st.write('Загрузите исходные признаки автомобилей. selling_price не требуется. Пример содержит все нужные столбцы.')
        st.download_button('Скачать пример CSV',(BASE/'example_input.csv').read_bytes(),'example_input.csv','text/csv')
        upload=st.file_uploader('CSV с признаками',type=['csv'])
        if upload is not None:
            try:
                frame=pd.read_csv(upload)
                result=predict_frame(frame)
                st.dataframe(result,use_container_width=True)
                if (result.predicted_price_INR<0).any():st.warning('Есть отрицательные прогнозы — проверьте строки и ограничения модели.')
                if pd.to_numeric(result.year,errors='coerce').gt(2020).any():st.warning('Часть автомобилей новее обучающего диапазона.')
                st.download_button('Скачать прогнозы',result.to_csv(index=False).encode('utf-8-sig'),'predictions.csv','text/csv')
            except (ValueError,TypeError,pd.errors.ParserError,UnicodeDecodeError) as e:
                st.error(str(e))
with tabs[1]:
    st.subheader('Обучающая выборка')
    c1,c2,c3=st.columns(3)
    c1.metric('Автомобилей после удаления дублей',len(raw))
    c2.metric('Медианная цена, INR',f'{raw.selling_price.median():,.0f}')
    c3.metric('Выбранная модель',bundle['name'])
    a,b=st.columns(2)
    with a:
        fig,ax=plt.subplots(figsize=(6,4));ax.hist(np.log10(raw.selling_price),bins=35,color='#3476bc')
        ax.set(xlabel='log10(price INR)',ylabel='Cars',title='Price distribution');st.pyplot(fig);plt.close(fig)
    with b:
        fig,ax=plt.subplots(figsize=(6,4));sns.boxplot(data=raw,x='transmission',y='selling_price',ax=ax)
        ax.set_yscale('log');ax.set(ylabel='Price INR (log)',title='Transmission and price');st.pyplot(fig);plt.close(fig)
    st.subheader('Сравнение моделей на фиксированном test')
    metrics=pd.read_csv(BASE/'results/metrics.csv')
    st.dataframe(metrics,use_container_width=True)
    st.caption('within_10pct — доля прогнозов с ошибкой не более 10%. Финальная модель выбрана по CV R², не по этой таблице test.')
with tabs[2]:
    st.subheader('Коэффициенты выбранной модели')
    coefficients=pd.Series(bundle['model'].named_steps['model'].coef_,
       index=bundle['model'].named_steps['preprocess'].get_feature_names_out())
    count=st.slider('Сколько коэффициентов показать',5,min(40,len(coefficients)),15)
    largest=coefficients.loc[coefficients.abs().nlargest(count).index].sort_values()
    fig,ax=plt.subplots(figsize=(9,max(4,count*.25)));largest.plot.barh(ax=ax,color=['#bb5c56' if x<0 else '#3476bc' for x in largest])
    ax.set_xlabel('Coefficient (INR)');st.pyplot(fig);plt.close(fig)
    st.caption('Числовые признаки стандартизованы: коэффициент соответствует изменению на одно train-стандартное отклонение. Категориальные — разница с базовой категорией. Это разные интерпретации, а не единая шкала важности. Коррелирующие признаки делают причинное толкование неверным.')
    st.dataframe(coefficients.rename('coefficient_INR').to_frame(),use_container_width=True)
