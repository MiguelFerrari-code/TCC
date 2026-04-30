import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

print("[GE-BOT] Iniciando a Análise de Componentes Principais (PCA)...")

# 1. Carregando os dados
df = pd.read_csv('dataset_caracteristicas_bracol.csv')

# 2. Selecionando apenas as colunas numéricas (nossas "features")
features = ['Media_R', 'Media_G', 'Media_B', 'Desvio_R', 'Desvio_G', 'Desvio_B', 'Area_Lesao_Pixels']
X = df[features]
y = df['Doenca_Nome']

# 3. Padronização (Obrigatório para PCA)
# Como a "Área" tem valores na casa dos milhares e a "Cor" vai de 0 a 255, 
# precisamos nivelar tudo para a mesma escala matemática.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Aplicando o PCA (Reduzindo 7 dimensões para apenas 2 para conseguirmos desenhar no gráfico)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Adicionando os resultados no dataframe para plotar
df['PCA1'] = X_pca[:, 0]
df['PCA2'] = X_pca[:, 1]

# Calculando o quanto de informação esses 2 componentes conseguiram reter
variancia_explicada = pca.explained_variance_ratio_
print(f"[GE-BOT] Variância retida pelo PCA1: {variancia_explicada[0]*100:.2f}%")
print(f"[GE-BOT] Variância retida pelo PCA2: {variancia_explicada[1]*100:.2f}%")

# 5. Plotando o Gráfico do PCA
sns.set_theme(style="whitegrid")
cores_doencas = {'Ferrugem': '#d95f02', 'Phoma': '#7570b3', 'Bicho-mineiro': '#1b9e77', 'Cercospora': '#e7298a'}

plt.figure(figsize=(10, 8))
# Desenhando os pontos
sns.scatterplot(
    x='PCA1', y='PCA2', 
    hue='Doenca_Nome', 
    palette=cores_doencas, 
    data=df, 
    alpha=0.7, # Deixa os pontos um pouco transparentes
    s=30       # Tamanho da bolinha
)

plt.title('Projeção PCA (2D) das Características das Lesões', fontsize=15)
plt.xlabel(f'Componente Principal 1 ({variancia_explicada[0]*100:.2f}% da variância)', fontsize=12)
plt.ylabel(f'Componente Principal 2 ({variancia_explicada[1]*100:.2f}% da variância)', fontsize=12)
plt.legend(title='Classe da Doença')
plt.tight_layout()

# Salvando a imagem
plt.savefig('grafico_4_pca.png', dpi=300)
print("[GE-BOT] Gráfico PCA salvo com sucesso na sua pasta!")
plt.show()