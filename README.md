# 📊 TrackerPro - Suíte de Análise Financeira & Bancária

O **TrackerPro** é um projeto modular desenvolvido em Python para análise de dados no setor financeiro. Ele combina técnicas de **Machine Learning** (Classificação) e **Séries Temporais** para auxiliar na tomada de decisão estratégica.

## 📂 Estrutura do Projeto

O projeto é composto por dois módulos principais:

### 1. Classificação de Perfil Bancário (`classificando_bancos.py`)
* **Objetivo:** Categorizar instituições financeiras com base em métricas operacionais.
* **Técnica:** Machine Learning Supervisionado (Random Forest).
* **Dados:** Analisa Volume de Ativos, Agressividade Comercial e Saldo Líquido.

### 2. Previsão de Câmbio - Dólar (`previsao_dolar.py`)
* **Objetivo:** Predizer a cotação futura do par USD/BRL.
* **Técnica:** Análise de Séries Temporais (Facebook Prophet).
* **Dados:** Histórico de cotações extraído via API.

## 🛠 Tecnologias Utilizadas
* **Python 3.12**
* **Scikit-learn:** Para o modelo de classificação Random Forest.
* **Pandas:** Manipulação e estruturação dos DataFrames.
* **Prophet / Yfinance:** Módulo de previsão.

## autor
Leonardo Vinícius Boldrini Silva
