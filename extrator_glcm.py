import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from skimage.feature import graycomatrix, graycoprops

# Dicionário oficial
MAPA_CLASSES = {0: 'Cercospora', 1: 'Bicho-mineiro', 2: 'Phoma', 3: 'Ferrugem'}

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

print("[GE-BOT] Iniciando a Nova Extração (Cor + Área + Textura GLCM)...")

arquivos_txt = [f for f in os.listdir(caminho_labels) if f.endswith('.txt')]

for arquivo_txt in tqdm(arquivos_txt, desc="Processando Imagens"):
    caminho_txt_completo = os.path.join(caminho_labels, arquivo_txt)
    
    if os.path.getsize(caminho_txt_completo) == 0: continue
        
    nome_imagem = arquivo_txt.replace('.txt', '.jpg')
    caminho_img_completo = os.path.join(caminho_imagens, nome_imagem)
    
    if os.path.exists(caminho_img_completo):
        img = cv2.imread(caminho_img_completo)
        if img is None: continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Para textura GLCM, precisamos da imagem em tons de cinza
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) 
        
        alt_img, larg_img, _ = img.shape
        
        with open(caminho_txt_completo, 'r') as f:
            linhas = f.readlines()
            
        for linha in linhas:
            id_classe, x_min, y_min, x_max, y_max = yolo_para_pixel(linha, larg_img, alt_img)
            
            recorte_rgb = img_rgb[y_min:y_max, x_min:x_max]
            recorte_gray = img_gray[y_min:y_max, x_min:x_max]
            
            # Precisamos de um recorte de pelo menos 2x2 pixels para calcular a matriz de textura
            if recorte_rgb.shape[0] >= 2 and recorte_rgb.shape[1] >= 2:
                # 1. Cor (mantemos as antigas para a tabela ficar completa)
                media_r = np.mean(recorte_rgb[:, :, 0])
                media_g = np.mean(recorte_rgb[:, :, 1])
                media_b = np.mean(recorte_rgb[:, :, 2])
                
                # 2. Área
                area = recorte_rgb.shape[0] * recorte_rgb.shape[1]
                
                # 3. TEXTURA (GLCM - O Pulo do Gato)
                # distances=[1] analisa o pixel vizinho imediato; angles=[0] analisa na horizontal
                glcm = graycomatrix(recorte_gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
                
                contraste = graycoprops(glcm, 'contrast')[0, 0]
                homogeneidade = graycoprops(glcm, 'homogeneity')[0, 0]
                energia = graycoprops(glcm, 'energy')[0, 0]
                correlacao = graycoprops(glcm, 'correlation')[0, 0]
                
                dados_extraidos.append({
                    'Arquivo': nome_imagem,
                    'Doenca_ID': id_classe,
                    'Doenca_Nome': MAPA_CLASSES[id_classe],
                    'Media_R': media_r,
                    'Media_G': media_g,
                    'Media_B': media_b,
                    'Area_Lesao_Pixels': area,
                    'GLCM_Contraste': contraste,
                    'GLCM_Homogeneidade': homogeneidade,
                    'GLCM_Energia': energia,
                    'GLCM_Correlacao': correlacao
                })

df_caracteristicas_novas = pd.DataFrame(dados_extraidos)

# NOVO ARQUIVO: Protegendo os seus dados anteriores
df_caracteristicas_novas.to_csv('dataset_caracteristicas_com_textura.csv', index=False)

print("\n[GE-BOT] Extração Avançada concluída!")
print(f"Novo arquivo 'dataset_caracteristicas_com_textura.csv' gerado com sucesso.")
print(f"Total de lesões processadas com atributos de textura: {len(df_caracteristicas_novas)}")