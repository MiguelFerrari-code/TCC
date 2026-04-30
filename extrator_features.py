import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# Dicionário oficial mapeado a partir do data.yaml
MAPA_CLASSES = {
    0: 'Cercospora',
    1: 'Bicho-mineiro',
    2: 'Phoma',
    3: 'Ferrugem'
}

# Caminhos da pasta de TREINO
caminho_imagens = './train/images'
caminho_labels = './train/labels'

dados_extraidos = []

def yolo_para_pixel(linha, larg_img, alt_img):
    valores = linha.strip().split()
    id_classe = int(valores[0])
    x_c, y_c, larg_caixa, alt_caixa = map(float, valores[1:5])
    
    x_min = int((x_c - larg_caixa / 2) * larg_img)
    y_min = int((y_c - alt_caixa / 2) * alt_img)
    x_max = int((x_c + larg_caixa / 2) * larg_img)
    y_max = int((y_c + alt_caixa / 2) * alt_img)
    return id_classe, max(0, x_min), max(0, y_min), x_max, y_max

print("[GE-BOT] Iniciando a extração de características da pasta TRAIN...")

arquivos_txt = [f for f in os.listdir(caminho_labels) if f.endswith('.txt')]

# Usando o tqdm para a barra de progresso
for arquivo_txt in tqdm(arquivos_txt, desc="Processando Imagens"):
    caminho_txt_completo = os.path.join(caminho_labels, arquivo_txt)
    
    # Pula folhas saudáveis (sem anotação)
    if os.path.getsize(caminho_txt_completo) == 0: 
        continue
        
    nome_imagem = arquivo_txt.replace('.txt', '.jpg')
    caminho_img_completo = os.path.join(caminho_imagens, nome_imagem)
    
    if os.path.exists(caminho_img_completo):
        img = cv2.imread(caminho_img_completo)
        if img is None:
            continue # Pula se a imagem estiver corrompida
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        alt_img, larg_img, _ = img.shape
        
        with open(caminho_txt_completo, 'r') as f:
            linhas = f.readlines()
            
        for linha in linhas:
            id_classe, x_min, y_min, x_max, y_max = yolo_para_pixel(linha, larg_img, alt_img)
            
            recorte = img_rgb[y_min:y_max, x_min:x_max]
            
            if recorte.size > 0:
                media_r = np.mean(recorte[:, :, 0])
                media_g = np.mean(recorte[:, :, 1])
                media_b = np.mean(recorte[:, :, 2])
                
                # Desvio padrão para dar uma noção básica de textura/variação
                std_r = np.std(recorte[:, :, 0])
                std_g = np.std(recorte[:, :, 1])
                std_b = np.std(recorte[:, :, 2])
                
                dados_extraidos.append({
                    'Arquivo': nome_imagem,
                    'Doenca_ID': id_classe,
                    'Doenca_Nome': MAPA_CLASSES[id_classe],
                    'Media_R': media_r,
                    'Media_G': media_g,
                    'Media_B': media_b,
                    'Desvio_R': std_r,
                    'Desvio_G': std_g,
                    'Desvio_B': std_b,
                    'Area_Lesao_Pixels': recorte.shape[0] * recorte.shape[1]
                })

df_caracteristicas = pd.DataFrame(dados_extraidos)
df_caracteristicas.to_csv('dataset_caracteristicas_bracol.csv', index=False)

print("\n[GE-BOT] Extração concluída com sucesso!")
print(f"Total de lesões extraídas: {len(df_caracteristicas)}")
print("\nResumo das amostras capturadas por doença:")
print(df_caracteristicas['Doenca_Nome'].value_counts())