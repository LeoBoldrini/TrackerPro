import yfinance as yf
from prophet import Prophet
import pandas as pd
from datetime import datetime

# Baixar dados do dólar
dolar = yf.download("USDBRL=X", start="2020-01-01", progress=False)
dolar = dolar.reset_index()

# Manter somente as colunas de data e fechamento
df = dolar[['Date', 'Close']]
df.columns = ['ds', 'y']

# Garantir que os dados estejam limpos
df['ds'] = pd.to_datetime(df['ds'])
df['y'] = pd.to_numeric(df['y'], errors='coerce')
df = df.dropna()

# Criar modelo Prophet
modelo = Prophet(daily_seasonality=True)
modelo.fit(df)

# Prever para o próximo dia
futuro = modelo.make_future_dataframe(periods=1)
previsao = modelo.predict(futuro)

# Pegar apenas a última linha (previsão futura)
resultado = previsao[['ds', 'yhat']].tail(1)
resultado.columns = ['data_previsao', 'cotacao_prevista']

# Salvar em CSV
resultado.to_csv('cotacao_previsao.csv', index=False)

print("✅ Previsão salva em 'cotacao_previsao.csv'")
print(resultado)
