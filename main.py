from ultralytics import YOLO
import cv2
import time
import random

# Modelo YOLO
# yolov8s.pt (mais rápido)
# yolov8x.pt (mais preciso)
# yolov8n.pt (rápido e leve)
model = YOLO('yolov8n.pt')


CONFIDENCE_THRESHOLD = 0.5 
SOURCE = 0 
SAVE_RESULTS = True
OUTPUT_FILE = 'video.avi'

# Definir cores aleatórias para cada classe
COLORS = {i: (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for i in range(100)}

# Dicionário de tradução para o português
TRANSLATIONS = {
    'person': 'pessoa',
    'bicycle': 'bicicleta',
    'car': 'carro',
    'motorcycle': 'moto',
    'airplane': 'avião',
    'bus': 'ônibus',
    'train': 'trem',
    'truck': 'caminhão',
    'boat': 'barco',
    'traffic light': 'semáforo',
    'fire hydrant': 'hidrante',
    'stop sign': 'placa de pare',
    'parking meter': 'parquímetro',
    'bench': 'banco',
    'bird': 'pássaro',
    'cat': 'gato',
    'dog': 'cachorro',
    'horse': 'cavalo',
    'sheep': 'ovelha',
    'cow': 'vaca',
    'elephant': 'elefante',
    'bear': 'urso',
    'zebra': 'zebra',
    'giraffe': 'girafa',
    'backpack': 'mochila',
    'umbrella': 'guarda-chuva',
    'handbag': 'bolsa',
    'tie': 'gravata',
    'suitcase': 'mala',
    'frisbee': 'frisbee',
    'skis': 'esquis',
    'snowboard': 'snowboard',
    'sports ball': 'bola esportiva',
    'kite': 'pipa',
    'baseball bat': 'taco de beisebol',
    'baseball glove': 'luva de beisebol',
    'skateboard': 'skate',
    'surfboard': 'prancha de surfe',
    'tennis racket': 'raquete de tênis',
    'bottle': 'garrafa',
    'wine glass': 'taça de vinho',
    'cup': 'copo',
    'fork': 'garfo',
    'knife': 'faca',
    'spoon': 'colher',
    'bowl': 'tigela',
    'banana': 'banana',
    'apple': 'maçã',
    'sandwich': 'sanduíche',
    'orange': 'laranja',
    'broccoli': 'brócolis',
    'carrot': 'cenoura',
    'hot dog': 'cachorro-quente',
    'pizza': 'pizza',
    'donut': 'rosquinha',
    'cake': 'bolo',
    'chair': 'cadeira',
    'couch': 'sofá',
    'potted plant': 'planta em vaso',
    'bed': 'cama',
    'dining table': 'mesa de jantar',
    'toilet': 'vaso sanitário',
    'tv': 'televisão',
    'laptop': 'notebook',
    'mouse': 'mouse',
    'remote': 'controle remoto',
    'keyboard': 'teclado',
    'cell phone': 'celular',
    'microwave': 'micro-ondas',
    'oven': 'forno',
    'toaster': 'torradeira',
    'sink': 'pia',
    'refrigerator': 'geladeira',
    'book': 'livro',
    'clock': 'relógio',
    'vase': 'vaso',
    'scissors': 'tesoura',
    'teddy bear': 'urso de pelúcia',
    'hair drier': 'secador de cabelo',
    'toothbrush': 'escova de dentes'
}

# Inicializar a captura de vídeo
cap = cv2.VideoCapture(SOURCE)

# Configurações para salvar o vídeo
if SAVE_RESULTS:
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(OUTPUT_FILE, fourcc, 20.0, (640, 480))

# Loop de detecção
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    start_time = time.time()

    # Realizar a predição
    results = model.predict(frame, conf=CONFIDENCE_THRESHOLD)

    # Processar os resultados
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Coordenadas da caixa
            confidence = box.conf[0]  # Confiança
            class_id = int(box.cls[0])  # ID da classe
            label = model.names[class_id]  # Nome da classe

            # Traduzir o nome da classe, se disponível
            translated_label = TRANSLATIONS.get(label, label)

            # Definir a cor com base na classe
            color = COLORS.get(class_id, (0, 255, 0))

            # Desenhar a caixa de detecção
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f'{translated_label}: {confidence:.2f}', (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Mostrar FPS
    fps = 1 / (time.time() - start_time)
    cv2.putText(frame, f'FPS: {fps:.2f}', (10, 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # Exibir o vídeo
    cv2.imshow('YOLO Detection', frame)

    # Salvar o vídeo, se configurado
    if SAVE_RESULTS:
        out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
if SAVE_RESULTS:
    out.release()
cv2.destroyAllWindows()
