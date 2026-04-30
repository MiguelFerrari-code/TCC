import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

print("[GE-BOT] Iniciando a Análise PCA Avançada (Cor + Área + Textura)...")

# 1. Carregando o NOVO dataset
df = pd.read_csv('dataset_caracteristicas_com_textura.csv')

# 2. Nossas "features" agora incluem o arsenal completo
features = [
    'Media_R', 'Media_G', 'Media_B', 
    'Area_Lesao_Pixels', 
    'GLCM_Contraste', 'GLCM_Homogeneidade', 'GLCM_Energia', 'GLCM_Correlacao'
]

X = df[features]
y = df['Doenca_Nome']

# 3. Padronização (Ainda mais crucial agora que temos métricas tão diferentes)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Aplicando o PCA (Reduzindo 8 dimensões para 2)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

df['PCA1'] = X_pca[:, 0]
df['PCA2'] = X_pca[:, 1]

variancia_explicada = pca.explained_variance_ratio_
print(f"[GE-BOT] Variância retida pelo PCA1: {variancia_explicada[0]*100:.2f}%")
print(f"[GE-BOT] Variância retida pelo PCA2: {variancia_explicada[1]*100:.2f}%")
print(f"[GE-BOT] Variância Total Explicada (2D): {(variancia_explicada[0] + variancia_explicada[1])*100:.2f}%")

# 5. Plotando o Gráfico do PCA Avançado
sns.set_theme(style="whitegrid")
cores_doencas = {'Ferrugem': '#d95f02', 'Phoma': '#7570b3', 'Bicho-mineiro': '#1b9e77', 'Cercospora': '#e7298a'}

plt.figure(figsize=(10, 8))
sns.scatterplot(
    x='PCA1', y='PCA2', 
    hue='Doenca_Nome', 
    palette=cores_doencas, 
    data=df, 
    alpha=0.7, 
    s=30       
)

plt.title('Projeção PCA (2D) - Cor + Área + Textura GLCM', fontsize=15)
plt.xlabel(f'Componente Principal 1 ({variancia_explicada[0]*100:.2f}% da variância)', fontsize=12)
plt.ylabel(f'Componente Principal 2 ({variancia_explicada[1]*100:.2f}% da variância)', fontsize=12)
plt.legend(title='Classe da Doença')
plt.tight_layout()

# Salvando a imagem com um novo nome
plt.savefig('grafico_5_pca_textura.png', dpi=300)
print("[GE-BOT] Gráfico PCA com Textura salvo com sucesso na sua pasta!")
plt.show()