from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st


@st.cache_data
def load_annual(path):
    sheets = pd.read_excel(path, sheet_name=['raw_monthly', 'raw_annual'])
    monthly = sheets['raw_monthly']
    fields = ['INR_per_USD', 'India_3M_Rate', 'US_3M_Rate']
    monthly[fields] = monthly[fields].apply(pd.to_numeric, errors='coerce')
    monthly['Year'] = pd.to_datetime(monthly['Date']).dt.year
    annual = sheets['raw_annual']
    for col in ['India_Inflation', 'US_Inflation']:
        annual[col] = pd.to_numeric(annual[col], errors='coerce')
    annual = monthly.groupby('Year')[fields].mean().join(annual.set_index('Year'))
    return annual.loc[2012:2024].dropna()


def calculate_ppp(annual, base_year):
    result = annual.copy()
    growth = (1 + result.India_Inflation / 100) / (1 + result.US_Inflation / 100)
    index = growth.cumprod()
    result['PPP'] = result.loc[base_year, 'INR_per_USD'] * index / index.loc[base_year]
    result.loc[base_year, 'PPP'] = result.loc[base_year, 'INR_per_USD']
    result['Misalignment'] = (result.INR_per_USD / result.PPP - 1) * 100
    return result


def status(value, threshold):
    if value > threshold:
        return 'USD Overvalued / INR Undervalued', 'red'
    if value < -threshold:
        return 'USD Undervalued / INR Overvalued', 'green'
    return 'Fairly Valued', 'gray'


def render_ppp(annual):
    with st.sidebar:
        st.header('PPP settings')
        base = st.select_slider('Base year', options=annual.index.tolist(), value=2012)
        threshold = st.slider('Misalignment threshold (%)', 0.0, 25.0, 5.0, 0.5)
    data = calculate_ppp(annual, base)
    latest = data.iloc[-1]
    st.subheader(f'{data.index[-1]} valuation snapshot')
    label, color = status(latest.Misalignment, threshold)
    st.badge(label, color=color)
    a, b, c = st.columns(3)
    a.metric('Actual spot', f'{latest.INR_per_USD:.2f} INR/USD')
    b.metric('PPP-implied spot', f'{latest.PPP:.2f} INR/USD')
    c.metric('Misalignment', f'{latest.Misalignment:+.2f}%')
    st.caption(f'PPP is anchored to the {base} annual average spot and calculated backward for years before the base. Positive misalignment means the USD trades above its PPP-implied value in INR.')

    line = go.Figure()
    for col, label, color in [('INR_per_USD', 'Actual spot', '#2563eb'), ('PPP', 'PPP-implied spot', '#a855f7')]:
        line.add_scatter(x=data.index, y=data[col], name=label, mode='lines+markers', line=dict(color=color), hovertemplate='%{x}: %{y:.2f} INR/USD')
    line.update_layout(title='Actual spot vs. PPP-implied spot', xaxis_title='Calendar year', yaxis_title='INR per USD', legend=dict(orientation='h'))
    line.update_xaxes(dtick=1)
    st.plotly_chart(line)

    colors = {'red': '#dc2626', 'green': '#16a34a', 'gray': '#94a3b8'}
    bar = go.Figure(go.Bar(x=data.index, y=data.Misalignment, name='Misalignment', marker_color=[colors[status(v, threshold)[1]] for v in data.Misalignment], hovertemplate='%{x}: %{y:+.2f}%<extra></extra>'))
    for level in sorted({-threshold, threshold}):
        bar.add_scatter(x=[data.index.min()-0.5, data.index.max()+0.5], y=[level, level], mode='lines', line=dict(dash='dash', color='#64748b'), name=f'{level:+g}% threshold' if level else '0% threshold')
    bar.update_layout(title='Currency misalignment by year', xaxis_title='Calendar year', yaxis_title='Misalignment (%)', showlegend=True)
    bar.update_xaxes(dtick=1)
    st.plotly_chart(bar)


def main():
    st.set_page_config(page_title='USD/INR Parity Dashboard', layout='wide')
    st.title('USD/INR Parity Dashboard')
    st.caption('Quote convention: S is INR per 1 USD. INR is the home currency; USD is the foreign currency. A rising S means INR depreciation and USD appreciation.')
    with st.sidebar:
        st.header('Assumptions')
        st.markdown('**Annual (2012–2024):** calendar-year mean spot and nominal 3M rates; annual inflation; complete annual rows only. PPP assumes equilibrium in the selected base year. IFE uses realized inflation.')
        st.markdown('**Monthly:** rates in % p.a.; 3M horizon = 0.25 years; forwards are CIP-implied; the carry index rolls monthly from 100. April 2020 US rate uses the supplied interpolation.')
    annual = load_annual(Path(__file__).with_name('raw data.xlsx'))
    ppp, carry, fisher = st.tabs(['PPP & Currency Misalignment', 'Interest Rate Parity & Carry Tracker', 'International Fisher Effect'])
    with ppp:
        render_ppp(annual)
    with carry:
        render_carry(Path(__file__).with_name('raw data.xlsx'))
    with fisher:
        render_fisher(annual)


def calculate_fisher(annual, tolerance):
    d = annual.copy()
    d['Inflation differential'] = d.India_Inflation - d.US_Inflation
    d['Interest differential'] = d.India_3M_Rate - d.US_3M_Rate
    d['IFE gap'] = d['Interest differential'] - d['Inflation differential']
    d['India real rate'] = d.India_3M_Rate - d.India_Inflation
    d['US real rate'] = d.US_3M_Rate - d.US_Inflation
    d['Real rate differential'] = d['India real rate'] - d['US real rate']
    d['IFE status'] = np.where(d['IFE gap'].abs() <= tolerance, 'Holds', 'Deviates')
    x, y = d['Inflation differential'], d['Interest differential']
    slope, intercept = np.polyfit(x, y, 1)
    r2 = 1 - ((y - (intercept + slope*x))**2).sum() / ((y - y.mean())**2).sum()
    return d, slope, intercept, r2, x.corr(y)


def render_fisher(annual):
    with st.sidebar:
        st.header('International Fisher Effect settings')
        tolerance = st.slider('IFE tolerance (percentage points)', 0.0, 15.0, 2.0, 0.1)
    d, slope, intercept, r2, corr = calculate_fisher(annual, tolerance)
    x, y = d['Inflation differential'], d['Interest differential']
    holds = int(d['IFE status'].eq('Holds').sum())
    a, b, c = st.columns(3)
    a.metric('OLS slope', f'{slope:.3f}')
    b.metric('R-squared', f'{r2:.3f}')
    c.metric('Years IFE holds', f'{holds} / {len(d)}')
    st.caption(f'OLS intercept: {intercept:+.3f} pp · Pearson correlation: {corr:+.3f} · IFE benchmark: slope = 1, intercept = 0.')

    bounds = np.array([min(x.min(), y.min()), max(x.max(), y.max())])
    fig = go.Figure()
    fig.add_scatter(x=bounds, y=bounds, mode='lines', name='IFE benchmark (y = x)', line=dict(dash='dash', color='#64748b'))
    fig.add_scatter(x=bounds, y=intercept + slope*bounds, mode='lines', name='OLS fit', line=dict(color='#a855f7'))
    fig.add_scatter(x=x, y=y, text=d.index.astype(str), mode='markers+text', textposition='top center', name='Annual observations', marker=dict(size=8, color='#2563eb'))
    fig.update_layout(title='Interest differential vs. inflation differential', xaxis_title='Inflation differential (pp)', yaxis_title='Interest differential (pp)', legend=dict(orientation='h'))
    fig.update_yaxes(scaleanchor='x', scaleratio=1)
    st.plotly_chart(fig)

    fig = go.Figure()
    fig.add_scatter(x=d.index, y=x, mode='lines+markers', name='Inflation differential (left)', line=dict(color='#a855f7'))
    fig.add_scatter(x=d.index, y=y, mode='lines+markers', name='Interest differential (right)', yaxis='y2', line=dict(color='#2563eb'))
    pad = max(0.5, (bounds[1] - bounds[0]) * 0.1)
    shared_range = [bounds[0] - pad, bounds[1] + pad]
    fig.update_layout(title='Inflation and interest differentials by year', xaxis_title='Calendar year', yaxis=dict(title='Inflation differential (pp)', range=shared_range), yaxis2=dict(title='Interest differential (pp)', overlaying='y', side='right', range=shared_range, showgrid=False), legend=dict(orientation='h'))
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig)
    st.info(f'The fitted slope is {slope:.3f} versus the IFE benchmark of 1, and the intercept is {intercept:+.3f} pp versus 0. At ±{tolerance:g} pp, {holds} of {len(d)} years meet the IFE rule. This is a descriptive comparison with realized inflation; the data do not directly measure expected inflation.')
    with st.expander('Annual calculations and IFE status'):
        st.dataframe(d)


def calculate_carry(monthly):
    d = monthly.copy()
    d.index = pd.to_datetime(d.pop('Date')).dt.to_period('M')
    d = d.sort_index().reindex(pd.period_range(d.index.min(), d.index.max(), freq='M'))
    s, i, u = d.INR_per_USD, d.India_3M_Rate, d.US_3M_Rate
    h = 0.25
    d['Yield differential'] = i - u
    d['Annual spot change'] = (s / s.shift(12) - 1) * 100
    d['UIP deviation'] = d['Yield differential'] - d['Annual spot change']
    d['CIP-implied 3M forward'] = s * (1 + i*h/100) / (1 + u*h/100)
    d['Annualised forward premium'] = (d['CIP-implied 3M forward'] / s - 1) / h * 100
    d['CIP check'] = d['Annualised forward premium'] - d['Yield differential']
    d['3M carry return'] = (s * (1 + i*h/100) / s.shift(-3) - (1 + u*h/100)) * 100
    d['Annualised carry return'] = d['3M carry return'] * 4
    d['Profitable'] = (d['Annualised carry return'] > 0).where(d['Annualised carry return'].notna()).astype('boolean')
    r1 = s * (1 + i/1200) / s.shift(-1) - (1 + u/1200)
    factors = 1 + r1.shift(1)
    factors.iloc[0] = 1
    d['Cumulative carry index'] = 100 * factors.cumprod(skipna=False)
    window = d['Annualised carry return'].rolling(36, min_periods=36)
    sd = window.std(ddof=1)
    d['Profitability index'] = window.mean() / sd.where(sd > 0)
    d.index = d.index.to_timestamp()
    return d


def render_carry(path):
    d = calculate_carry(pd.read_excel(path, sheet_name='raw_monthly'))
    latest = d.iloc[-1]
    profitability = d['Profitability index'].dropna()
    date = d.index[-1].strftime('%b %Y')
    fig = go.Figure()
    fig.add_bar(x=d.index, y=d['Annual spot change'], name='Annual spot change', marker_color='#94a3b8')
    fig.add_scatter(x=d.index, y=d['Yield differential'], name='Yield differential', mode='lines', line=dict(color='#2563eb'))
    fig.update_layout(title='Yield differential vs. trailing 12-month spot change', xaxis_title='Calendar month', yaxis_title='Yield spread (pp) / spot change (%)', legend=dict(orientation='h'))
    st.plotly_chart(fig)
    for col, title, axis in [('Cumulative carry index', 'Cumulative carry index (1-month strategy)', 'Index (base 100)'), ('Profitability index', 'Uncovered Carry Trade Profitability Index (36 months)', 'Mean / sample standard deviation')]:
        fig = go.Figure(go.Scatter(x=d.index, y=d[col], mode='lines', name=col, connectgaps=False))
        fig.update_layout(title=title, xaxis_title='Calendar month', yaxis_title=axis, showlegend=True)
        if col == 'Profitability index':
            fig.add_scatter(x=[d.index.min(), d.index.max()], y=[0, 0], mode='lines', name='Zero benchmark', line=dict(dash='dash', color='#64748b'))
        st.plotly_chart(fig)

    def fmt(value, suffix='', digits=2):
        return f'{value:,.{digits}f}{suffix}' if pd.notna(value) else '—'

    st.subheader(f'Monthly snapshot · {date}')
    a, b, c = st.columns(3)
    a.metric('Yield differential', fmt(latest['Yield differential'], ' pp'))
    b.metric('Annual spot change', fmt(latest['Annual spot change'], '%'))
    c.metric('3M forward premium (annualised, implied)', fmt(latest['Annualised forward premium'], '%'))
    a, b, c = st.columns(3)
    label = profitability.index[-1].strftime('%b %Y') if not profitability.empty else 'unavailable'
    a.metric(f'Latest profitability index · {label}', fmt(profitability.iloc[-1] if not profitability.empty else None))
    b.metric('Average annualised carry return', fmt(d['Annualised carry return'].mean(), '%'))
    c.metric('Profitable months', fmt(d['Profitable'].mean() * 100, '%'))
    st.caption('3M returns are dated by trade entry; the final three months lack an exit spot. The carry KPIs use only observed returns. The 36-month index requires a full window and nonzero sample standard deviation. The US rate for April 2020 uses the supplied interpolation.')
    st.markdown(f"**CIP-implied 3M forward:** {fmt(latest['CIP-implied 3M forward'], ' INR/USD', 4)} · **CIP check:** {fmt(latest['CIP check'], ' pp', 4)}")
    st.caption('The forward is calculated, not market-quoted. The check is near zero but not necessarily zero: the exact annualised premium divides the yield differential by the USD 3M accrual factor.')
    with st.expander('Monthly calculations'):
        st.dataframe(d.rename_axis('Month'))


if __name__ == '__main__':
    main()
