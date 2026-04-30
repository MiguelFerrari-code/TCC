import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("[GE-BOT] Carregando os dados extraídos...")
df = pd.read_csv('dataset_caracteristicas_bracol.csv')

sns.set_theme(style="whitegrid")
cores_doencas = {'Ferrugem': '#d95f02', 'Phoma': '#7570b3', 'Bicho-mineiro': '#1b9e77', 'Cercospora': '#e7298a'}

# 1. Gráfico 1: Distribuição
plt.figure(figsize=(10, 6))
sns.countplot(
    data=df, 
    x='Doenca_Nome', 
    hue='Doenca_Nome', 
    palette=cores_doencas, 
    order=df['Doenca_Nome'].value_counts().index,
    legend=False
)
plt.title('Distribuição de Amostras por Doença (Dataset Bracol)', fontsize=14)
plt.xlabel('Classe da Doença', fontsize=12)
plt.ylabel('Quantidade de Lesões Extraídas', fontsize=12)
plt.tight_layout()
plt.savefig('grafico_1_distribuicao.png', dpi=300)
print("[GE-BOT] Gráfico 1 salvo! Feche a janela da imagem para continuar o código.")
plt.show()

# 2. Gráfico 2: Pairplot das Cores (A abordagem à prova de falhas)
print("[GE-BOT] Gerando gráfico de dispersão das cores (pode levar alguns segundos)...")

# O pulo do gato: embaralhamos tudo e pegamos as 130 primeiras de cada doença.
# Assim, não corremos nenhum risco do Pandas apagar a coluna Doenca_Nome.
df_amostra = df.sample(frac=1, random_state=42).groupby('Doenca_Nome').head(130)

g = sns.pairplot(df_amostra, vars=['Media_R', 'Media_G', 'Media_B'], hue='Doenca_Nome', palette=cores_doencas, diag_kind='kde')
g.fig.suptitle('Dispersão dos Canais de Cor RGB das Lesões', y=1.02, fontsize=14)
plt.savefig('grafico_2_dispersao_rgb.png', dpi=300)
print("[GE-BOT] Gráfico 2 salvo! Feche a janela da imagem para continuar o código.")
plt.show()

# 3. Gráfico 3: Boxplot da Área
print("[GE-BOT] Gerando gráfico de área das lesões...")
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='Doenca_Nome', y='Area_Lesao_Pixels', hue='Doenca_Nome', palette=cores_doencas, legend=False)
plt.title('Tamanho Médio das Lesões por Doença', fontsize=14)
plt.xlabel('Classe da Doença', fontsize=12)
plt.ylabel('Área da Lesão (em Pixels)', fontsize=12)
plt.ylim(0, df['Area_Lesao_Pixels'].quantile(0.95)) 
plt.tight_layout()
plt.savefig('grafico_3_area_lesoes.png', dpi=300)
print("[GE-BOT] Gráfico 3 salvo!")
plt.show()

print("[GE-BOT] Análise visual concluída com sucesso 100%!")