import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ========== CLASSIFICAÇÃO DOS BANCOS (20 bancos) ==========

dados_bancos = pd.DataFrame({
    'Instituicao': [
        'Itaú', 'Bradesco', 'BTG Pactual', 'Goldman Sachs', 'XP', 'Safra',
        'Morgan Stanley', 'Credit Suisse', 'Santander', 'UBS',
        'Banco do Brasil', 'HSBC', 'Citi', 'Banco Pan', 'Banco Inter',
        'Deutsche Bank', 'Banco Original', 'Nomura', 'BofA Merrill Lynch', 'Banrisul'
    ],
    'Volume': [15000, 12000, 18000, 22000, 16000, 11000, 25000, 21000, 17000, 24000,
               14000, 23000, 19500, 12500, 13500, 20000, 15500, 18500, 19000, 13000],
    'Agressividade': [0.7, 0.4, 0.8, 0.9, 0.6, 0.3, 0.95, 0.88, 0.5, 0.92,
                      0.55, 0.89, 0.65, 0.35, 0.45, 0.75, 0.5, 0.85, 0.7, 0.4],
    'Saldo_Liquido': [300, -5000, 800, -1200, 400, -300, 1550, 900, 350, -800,
                      500, -900, 600, -4500, 200, -1100, 700, 1000, -200, 150],
    'Grupo': [
        'Banco Nacional Comprador', 'Banco Nacional Vendedor',
        'Banco Nacional Comprador', 'Estrangeiro Vendedor',
        'Banco Nacional Comprador', 'Banco Nacional Vendedor',
        'Estrangeiro Vendedor', 'Estrangeiro Comprador',
        'Banco Nacional Comprador', 'Estrangeiro Vendedor',
        'Banco Nacional Comprador', 'Estrangeiro Comprador',
        'Estrangeiro Comprador', 'Banco Nacional Vendedor',
        'Banco Nacional Comprador', 'Estrangeiro Vendedor',
        'Banco Nacional Comprador', 'Estrangeiro Comprador',
        'Estrangeiro Vendedor', 'Banco Nacional Vendedor'
    ]
})

# Separar variáveis
X = dados_bancos[['Volume', 'Agressividade', 'Saldo_Liquido']]
y = dados_bancos['Grupo']

# Treino/teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Modelo
modelo_rf = RandomForestClassifier(n_estimators=100, random_state=42)
modelo_rf.fit(X_train, y_train)

# Previsão
dados_bancos['Classificacao_Prevista'] = modelo_rf.predict(X)

# Exportar CSV
dados_bancos.to_csv("classificacao_bancos.csv", index=False)
print("✅ Classificação dos 20 bancos salva como 'classificacao_bancos.csv'")
