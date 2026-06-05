import os
import cv2
import numpy as np
import random
import albumentations as A

def high_light_adjust(mean, std):
    """Ajusta os níveis de brilho para uma versão high light"""
    if mean <= 0.4:
        brightness = random.uniform(0.4, 0.6)
    elif mean <= 0.5:
        brightness = random.uniform(0.3, 0.5)
    elif mean <= 0.6:
        brightness = random.uniform(0.2, 0.4)
    else:
        brightness = random.uniform(0.1, 0.3)
    return brightness

def low_light_adjust(mean, std):
    """Ajusta os níveis de brilho para uma versão low light"""
    if mean <= 0.4:
        factor = random.uniform(0.6, 0.8)  # 40-20% do brilho original
    elif mean <= 0.5:
        factor = random.uniform(0.5, 0.7)  # 50-30% do brilho original
    elif mean <= 0.6:
        factor = random.uniform(0.4, 0.6)  # 60-40% do brilho original
    else:
        factor = random.uniform(0.3, 0.5)  # 70-50% do brilho original
    return factor

def process_image(input_path, output_dir_high, output_dir_low):
    """
    Processa uma imagem, criando versões high light e low light
    e salvando-as redimensionadas para 256x256 em pastas separadas
    """
    # Criar diretórios de saída se não existirem
    if not os.path.exists(output_dir_high):
        os.makedirs(output_dir_high)
    if not os.path.exists(output_dir_low):
        os.makedirs(output_dir_low)
    
    # Ler a imagem
    image = cv2.imread(input_path)
    if image is None:
        print(f"Erro ao ler a imagem: {input_path}")
        return
    
    # Converter BGR para RGB (cv2 lê como BGR)
    image = image[:,:,::-1].copy()
    
    # Calcular estatísticas da imagem para ajuste de luz
    mean = np.round(np.mean(image)/255, 1)
    std = np.round(np.std(image)/255, 2)
    print(f"Estatísticas da imagem - Mean: {mean}, Std: {std}")
    
    # Ajustar o brilho para versão high light usando ColorJitter
    transform_light_high = A.Compose([
        A.ColorJitter(brightness=(1.0, 1.0 + high_light_adjust(mean, std)), contrast=0, saturation=0, hue=0, p=1.0),
    ])
    
    # Para low light, usamos uma abordagem direta de multiplicação de pixel
    data_high = transform_light_high(image=image)["image"]
    
    # Para low light, vamos multiplicar diretamente pelos pixels
    factor = low_light_adjust(mean, std)
    data_low = (image * factor).astype(np.uint8)
    
    # Definir transformação para redimensionamento
    transform_resize = A.Compose([
        A.Resize(height=256, width=256),
    ])
    
    # Redimensionar imagens
    data_low_resized = transform_resize(image=data_low)["image"]
    data_high_resized = transform_resize(image=data_high)["image"]
    
    # Extrair nome do arquivo original com extensão
    filename = os.path.basename(input_path)
    
    # Salvar imagens com o mesmo nome da imagem original - converter de volta para BGR para o cv2.imwrite
    cv2.imwrite(os.path.join(output_dir_low, filename), data_low_resized[:,:,::-1])
    cv2.imwrite(os.path.join(output_dir_high, filename), data_high_resized[:,:,::-1])
    
    print(f"Imagens salvas:")
    print(f"  High: {os.path.join(output_dir_high, filename)}")
    print(f"  Low: {os.path.join(output_dir_low, filename)}")
    
    return data_low_resized, data_high_resized

def process_all_images_in_folder():
    # CONFIGURE AQUI OS DIRETÓRIOS DE ENTRADA E SAÍDA
    input_folder = "/home/pdi/Documents/Tati/pre-processing/UIEB/val"
    output_folder = "/home/pdi/Documents/Tati/pre-processing/output"
    
    # Criar subpastas para high e low
    output_folder_high = os.path.join(output_folder, "high")
    output_folder_low = os.path.join(output_folder, "low")
    
    # Verificar se a pasta de entrada existe
    if not os.path.exists(input_folder):
        print(f"A pasta de entrada '{input_folder}' não existe!")
        return
    
    # Listar todos os arquivos na pasta de entrada
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = [f for f in os.listdir(input_folder) if 
                  os.path.isfile(os.path.join(input_folder, f)) and 
                  os.path.splitext(f.lower())[1] in image_extensions]
    
    if not image_files:
        print(f"Nenhuma imagem encontrada na pasta '{input_folder}'!")
        return
    
    # Processar cada imagem
    for image_file in image_files:
        input_path = os.path.join(input_folder, image_file)
        print(f"\nProcessando: {input_path}")
        process_image(input_path, output_folder_high, output_folder_low)
    
    print(f"\nProcessamento concluído! {len(image_files)} imagens foram processadas.")
    print(f"Imagens high light salvas em: {output_folder_high}")
    print(f"Imagens low light salvas em: {output_folder_low}")

if __name__ == "__main__":
    # Executar o processamento de todas as imagens
    process_all_images_in_folder()
