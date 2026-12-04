import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(page_title='Чувава', layout='wide')

TRAIN_URL = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv'


@st.cache_resource
def load_artifacts(path: str = 'model_artifacts.pkl') -> dict:
    with open(path, 'rb') as f:
        return pickle.load(f)


@st.cache_data
def load_train_data() -> pd.DataFrame:
    df = pd.read_csv(TRAIN_URL)
    df = df.drop_duplicates(
        subset=[c for c in df.columns if c != 'selling_price'], keep='first'
    ).reset_index(drop=True)
    df['mileage'] = df['mileage'].astype(str).str.extract(r'(\d+\.?\d*)').astype(float)
    df['engine'] = df['engine'].astype(str).str.extract(r'(\d+)').astype(float)
    df['max_power'] = df['max_power'].astype(str).str.extract(r'(\d+\.?\d*)').astype(float)
    return df


def preprocess_input(df_raw: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    df = df_raw.copy()
    num_cols = artifacts['num_cols']
    cat_cols = artifacts['cat_cols']
    medians = artifacts['medians']

    for col, pattern in [
        ('mileage', r'(\d+\.?\d*)'),
        ('engine', r'(\d+)'),
        ('max_power', r'(\d+\.?\d*)'),
    ]:
        if col in df.columns and df[col].dtype == object:
            df[col] = df[col].astype(str).str.extract(pattern).astype(float)

    for col in num_cols + ['seats']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(medians[col])

    df['engine'] = df['engine'].astype(int)
    df['seats'] = df['seats'].astype(int)

    ohe = artifacts['ohe']
    ohe.handle_unknown = 'ignore'
    ohe_df = pd.DataFrame(
        ohe.transform(df[cat_cols]),
        columns=ohe.get_feature_names_out(cat_cols),
        index=df.index,
    )

    X = df[num_cols].join(ohe_df)
    X_scaled = pd.DataFrame(
        artifacts['scaler'].transform(X),
        columns=X.columns,
        index=X.index,
    )
    return X_scaled


artifacts = load_artifacts()
df_train = load_train_data()

st.title('Предсказание стоимости автомобилей')

tab_eda, tab_predict, tab_weights = st.tabs(
    ['EDA', 'Предсказание цены', 'Веса модели']
)

with tab_eda:
    st.header('Разведочный анализ данных (EDA)')

    col1, col2 = st.columns(2)
    with col1:
        st.subheader('Распределение целевой переменной (selling_price)')
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df_train['selling_price'], bins=50, kde=True, ax=ax)
        ax.set_xlabel('Цена продажи')
        st.pyplot(fig)

    with col2:
        st.subheader('Зависимость цены от мощности (max_power)')
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=df_train, x='max_power', y='selling_price', alpha=0.4, ax=ax)
        ax.set_xlabel('Мощность (bhp)')
        ax.set_ylabel('Цена продажи')
        st.pyplot(fig)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader('Матрица корреляций числовых признаков')
        num_for_corr = ['year', 'selling_price', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(df_train[num_for_corr].corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
        st.pyplot(fig)

    with col4:
        st.subheader('Цена в зависимости от типа коробки передач')
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.boxplot(data=df_train, x='transmission', y='selling_price', ax=ax)
        ax.set_ylim(0, df_train['selling_price'].quantile(0.95))
        st.pyplot(fig)

with tab_predict:
    st.header('Прогноз стоимости автомобиля')
    mode = st.radio('Способ ввода данных:', ['Ввести параметры вручную', 'Загрузить CSV-файл'])

    if mode == 'Ввести параметры вручную':
        c1, c2, c3 = st.columns(3)
        with c1:
            year = st.number_input('Год выпуска (year)', min_value=1980, max_value=2025, value=2015)
            km_driven = st.number_input('Пробег, км (km_driven)', min_value=0, max_value=3000000, value=60000,
                                        step=1000)
            mileage = st.number_input('Расход, kmpl (mileage)', min_value=0.0, max_value=50.0, value=19.4, step=0.1)
        with c2:
            engine = st.number_input('Объём двигателя, CC (engine)', min_value=500, max_value=5000, value=1248, step=50)
            max_power = st.number_input('Мощность, bhp (max_power)', min_value=20.0, max_value=500.0, value=82.0,
                                        step=1.0)
            seats = st.selectbox('Количество мест (seats)', options=artifacts['categories']['seats'], index=2)
        with c3:
            fuel = st.selectbox('Тип топлива (fuel)', options=artifacts['categories']['fuel'])
            seller_type = st.selectbox('Продавец (seller_type)', options=artifacts['categories']['seller_type'])
            transmission = st.selectbox('Коробка передач (transmission)',
                                        options=artifacts['categories']['transmission'])
            owner = st.selectbox('Владелец (owner)', options=artifacts['categories']['owner'])

        if st.button('Рассчитать стоимость', type='primary'):
            input_df = pd.DataFrame([{
                'year': year,
                'km_driven': km_driven,
                'mileage': mileage,
                'engine': engine,
                'max_power': max_power,
                'fuel': fuel,
                'seller_type': seller_type,
                'transmission': transmission,
                'owner': owner,
                'seats': seats,
            }])
            X_proc = preprocess_input(input_df, artifacts)
            pred = artifacts['model'].predict(X_proc)[0]
            st.success(f'Предсказанная стоимость: **{pred:,.0f}**')

    else:
        uploaded_file = st.file_uploader('Загрузите CSV-файл с признаками автомобилей', type=['csv'])
        if uploaded_file is not None:
            df_input = pd.read_csv(uploaded_file)
            st.write('Загруженные данные (первые 5 строк):')
            st.dataframe(df_input.head())

            required_cols = set(artifacts['num_cols'] + artifacts['cat_cols'])
            missing_cols = required_cols - set(df_input.columns)
            if missing_cols:
                st.error(f'В файле отсутствуют обязательные столбцы: {", ".join(sorted(missing_cols))}')
            else:
                X_proc = preprocess_input(df_input, artifacts)
                preds = artifacts['model'].predict(X_proc)
                result_df = df_input.copy()
                result_df['predicted_price'] = np.round(preds, 2)

                st.write('Результаты предсказания:')
                st.dataframe(result_df.head(20))

                csv_bytes = result_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label='Скачать результаты (CSV)',
                    data=csv_bytes,
                    file_name='predictions.csv',
                    mime='text/csv',
                )

with tab_weights:
    st.header('Веса (коэффициенты) обученной модели Ridge')

    coefs = pd.DataFrame({
        'feature': artifacts['feature_names'],
        'coef': artifacts['model'].coef_,
    })
    coefs['abs_coef'] = coefs['coef'].abs()
    coefs = coefs.sort_values('coef')

    fig, ax = plt.subplots(figsize=(8, max(5, len(coefs) * 0.35)))
    colors = ['#d9534f' if v < 0 else '#2e86de' for v in coefs['coef']]
    ax.barh(coefs['feature'], coefs['coef'], color=colors)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Значение коэффициента (для стандартизованных признаков)')
    ax.set_title('Влияние признаков на стоимость автомобиля')
    st.pyplot(fig)

    st.dataframe(
        coefs[['feature', 'coef', 'abs_coef']].sort_values('abs_coef', ascending=False),
        use_container_width=True,
    )
