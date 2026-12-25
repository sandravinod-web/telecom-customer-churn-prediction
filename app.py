import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title='Customer Churn App', page_icon='📊', layout='wide')

st.markdown("""<style>
.block-container {padding: 3rem 2rem 0.5rem;}
div[data-testid="stVerticalBlock"] {gap: 0.5rem;}
label p {font-size: 0.75rem !important;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    df = pd.read_csv('Telco-Customer-Churn.csv')
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
    return df


@st.cache_resource
def load_model():
    return joblib.load('churn_model.pkl')


df = load_data()


def features():
    return df.drop(['customerID', 'Churn'], axis=1)


def score(customers):
    """Return the churn risk score (0 to 1) for each row."""
    data = features()
    customers = customers[data.columns]
    rows = pd.get_dummies(pd.concat([data, customers], ignore_index=True), dtype=int)
    saved = load_model()
    rows = rows.tail(len(customers)).reindex(columns=saved['columns'], fill_value=0)
    return saved['model'].predict_proba(rows)[:, 1]


def style(fig, title):
    fig.update_layout(title=title, height=230, margin=dict(l=10, r=10, t=40, b=10),
                      xaxis_title=None, yaxis_title=None, coloraxis_showscale=False)
    return fig


def dashboard():
    st.subheader('📊 Customer Churn Dashboard')
    st.caption('Random Forest test results: recall 75% | precision 53% | F1 0.62 | accuracy 76%')

    view = df.copy()
    st.sidebar.header('Filters')
    for column in ['Contract', 'InternetService', 'gender']:
        options = sorted(df[column].unique())
        chosen = st.sidebar.multiselect(column, options, default=options)
        view = view[view[column].isin(chosen)]
    if view.empty:
        st.warning('No customers match these filters.')
        return

    view['Churned'] = (view['Churn'] == 'Yes') * 100
    lost = view.loc[view['Churn'] == 'Yes', 'MonthlyCharges'].sum()
    cards = [('👥 Customers', f'{len(view):,}'),
             ('🚪 Churned', f"{(view['Churn'] == 'Yes').sum():,}"),
             ('📉 Churn rate', f"{view['Churned'].mean():.1f}%"),
             ('💸 Monthly charges of churned', f'{lost:,.0f}')]
    for box, (name, value) in zip(st.columns(4), cards):
        box.metric(name, value, border=True)

    view['Tenure (months)'] = pd.cut(view['tenure'], [-1, 12, 24, 48, 72],
                                     labels=['0-12', '13-24', '25-48', '49-72']).astype(str)
    row1 = st.columns(3)
    row2 = st.columns(3)

    pie = px.pie(view, names='Churn', hole=0.6, color='Churn',
                 color_discrete_map={'Yes': '#e45756', 'No': '#4c78a8'})
    row1[0].plotly_chart(style(pie, 'Churn share'))

    titles = {'Contract': 'Churn % by contract', 'InternetService': 'Churn % by internet service',
              'PaymentMethod': 'Churn % by payment method', 'Tenure (months)': 'Churn % by tenure (months)'}
    for box, column in zip([row1[1], row1[2], row2[0], row2[1]], titles):
        rate = view.groupby(column, as_index=False)['Churned'].mean()
        fig = px.bar(rate, x=column, y='Churned', text_auto='.1f', color='Churned',
                     color_continuous_scale='Reds', range_color=[0, 50])
        box.plotly_chart(style(fig, titles[column]))

    hist = px.histogram(view, x='MonthlyCharges', color='Churn', nbins=30,
                        color_discrete_map={'Yes': '#e45756', 'No': '#4c78a8'})
    row2[2].plotly_chart(style(hist, 'Monthly charges'))


@st.dialog('Prediction result', width='large')
def show_result(values):
    risk = score(pd.DataFrame([values]))[0]
    left, right = st.columns(2)
    gauge = go.Figure(go.Indicator(
        mode='gauge+number', value=risk * 100, number={'suffix': '%'},
        title={'text': 'Churn risk score'},
        gauge={'axis': {'range': [0, 100]}, 'bar': {'color': 'black'},
               'steps': [{'range': [0, 30], 'color': '#b7e4c7'},
                         {'range': [30, 50], 'color': '#ffe8a1'},
                         {'range': [50, 100], 'color': '#f4a6a6'}]}))
    gauge.update_layout(height=230, margin=dict(l=30, r=30, t=50, b=10))
    left.plotly_chart(gauge)
    with right:
        if risk > 0.5:
            st.error('Likely to churn')
        else:
            st.success('Likely to stay')
        st.markdown('**Suggested actions** (simple business rules, not model output)')
        tips = []
        if values['Contract'] == 'Month-to-month':
            tips.append('Offer a discount for a one-year contract.')
        if values['tenure'] <= 12:
            tips.append('Give extra onboarding support in the first year.')
        if values['PaymentMethod'] == 'Electronic check':
            tips.append('Encourage automatic payment.')
        if values['TechSupport'] == 'No':
            tips.append('Offer a tech support trial.')
        for tip in tips or ['No specific action needed.']:
            st.write('- ' + tip)


def prediction():
    st.subheader('🔮 Predict Customer Churn')
    st.caption('Enter the customer details, then click Predict. The result opens in a pop-up window.')
    saved = load_model()
    data = df.drop(['customerID', 'Churn'], axis=1)

    groups = {
        '👤 Customer': ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure'],
        '🌐 Services': ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                       'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
                       'StreamingMovies'],
        '💳 Billing': ['Contract', 'PaperlessBilling', 'PaymentMethod', 'MonthlyCharges',
                      'TotalCharges']}

    with st.form('customer'):
        values = {}
        for box, (title, columns) in zip(st.columns([1, 2, 1]), groups.items()):
            with box:
                st.markdown(f'**{title}**')
                # services are split into two columns to save height
                inner = st.columns(2) if len(columns) > 5 else [box]
                for i, column in enumerate(columns):
                    with inner[i % len(inner)]:
                        if column == 'SeniorCitizen':
                            values[column] = st.selectbox(column, [0, 1],
                                                          format_func=lambda v: 'Yes' if v else 'No')
                        elif not pd.api.types.is_numeric_dtype(data[column]):
                            values[column] = st.selectbox(column, sorted(data[column].unique()))
                        else:
                            values[column] = st.number_input(column, min_value=0.0,
                                                             value=float(data[column].median()))
        clicked = st.form_submit_button('🔮 Predict churn', type='primary', width='stretch')

    if clicked:
        show_result(values)


page = st.navigation([st.Page(dashboard, title='Home Dashboard', icon='📊', default=True),
                      st.Page(prediction, title='Prediction', icon='🔮')])
page.run()