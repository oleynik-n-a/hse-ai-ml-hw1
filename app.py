import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def load_model():
    with (BASE_DIR / 'model.pickle').open('rb') as file:
        return pickle.load(file)


def prepare_features(data, bundle):
    cols = bundle['num_cols'] + bundle['cat_cols']
    missing = [col for col in cols if col not in data.columns]
    if missing:
        raise ValueError('Не хватает столбцов: ' + ', '.join(missing))

    data = data[cols].copy()
    for col in bundle['num_cols'] + ['seats']:
        data[col] = pd.to_numeric(data[col].astype('string').str.split().str[0], errors='coerce')
        data[col] = data[col].fillna(bundle['medians'][col])
    data[['engine', 'seats']] = data[['engine', 'seats']].astype(int)

    unknown = []
    for col in bundle['cat_cols']:
        if (~data[col].isin(bundle['categories'][col])).any():
            unknown.append(col)
        data[col] = pd.Categorical(data[col], categories=bundle['categories'][col])

    encoded = pd.get_dummies(data, columns=bundle['cat_cols'], drop_first=True, dtype=float)
    return encoded.reindex(columns=bundle['feature_names'], fill_value=0), unknown


def main():
    import streamlit as st

    st.set_page_config(page_title='Стоимость автомобилей')
    st.title('Предсказание стоимости автомобилей')
    bundle = st.cache_resource(load_model)()

    st.header('Предсказание цены')
    st.write('Загрузите CSV с признаками автомобилей. Единицы измерения можно оставить.')
    st.download_button('Скачать пример CSV', (BASE_DIR / 'example.csv').read_bytes(), 'example.csv', 'text/csv')
    uploaded = st.file_uploader('CSV-файл', type='csv')
    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            if data.empty:
                raise ValueError('Файл не содержит строк.')
            X, unknown = prepare_features(data, bundle)
            if unknown:
                st.warning('Есть неизвестные или пропущенные категории: ' + ', '.join(unknown))
            result = data.copy()
            result['predicted_price'] = bundle['pipeline'].predict(X).round(2)
            if (result['predicted_price'] < 0).any():
                st.warning('Для некоторых объектов модель предсказала отрицательную цену.')
            st.dataframe(result)
            st.download_button('Скачать результат', result.to_csv(index=False).encode('utf-8'), 'predictions.csv', 'text/csv')
        except (ValueError, TypeError, pd.errors.ParserError) as error:
            st.error(str(error))

    st.header('Анализ тренировочных данных')
    eda = bundle['eda']
    st.subheader('Распределение цен')
    bins = np.asarray(eda['price_bins'])
    fig, ax = plt.subplots()
    ax.bar(bins[:-1], eda['price_counts'], width=np.diff(bins), align='edge', edgecolor='white')
    ax.set_xlabel('Цена')
    ax.set_ylabel('Количество машин')
    ax.ticklabel_format(style='plain', axis='x')
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader('Количество машин по году выпуска')
    st.bar_chart(pd.Series(eda['year_counts'], name='Количество').sort_index())
    st.subheader('Медианная цена по типу топлива')
    st.bar_chart(pd.Series(eda['fuel_medians'], name='Цена'))

    st.header('Коэффициенты модели Ridge')
    weights = pd.Series(bundle['pipeline'].named_steps['model'].coef_, index=bundle['feature_names'])
    weights = weights.reindex(weights.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(8, 8))
    weights.plot.barh(ax=ax)
    ax.set_xlabel('Коэффициент')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption('Коэффициенты показаны для стандартизованных признаков.')

    st.header('Качество моделей')
    metrics = pd.DataFrame(bundle['metrics']).T
    st.dataframe(metrics.style.format({'R2 train': '{:.4f}', 'R2 test': '{:.4f}', 'MSE train': '{:.3e}', 'MSE test': '{:.3e}', 'Business train': '{:.2%}', 'Business test': '{:.2%}'}))


if __name__ == '__main__':
    main()
