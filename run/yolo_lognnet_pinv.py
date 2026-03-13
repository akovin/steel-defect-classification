import os
import numpy as np
import torch
import cv2
from ultralytics import YOLO
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.utils import to_categorical
import pandas as pd
import xml.etree.ElementTree as ET
from pathlib import Path
from pyswarm import pso
import random
import time
import tracemalloc
import psutil
import json
import gc

# ФИКСАЦИЯ ВСЕХ ГЕНЕРАТОРОВ СЛУЧАЙНЫХ ЧИСЕЛ
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
os.environ['PYTHONHASHSEED'] = str(RANDOM_SEED)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

NUM_ROWS_LIST = [256, 191, 143, 107, 80, 59, 44, 33, 25, 19, 14, 10, 8, 6, 4, 3, 2, 1]

CLASSES = {
    'crazing': 0, 'inclusion': 1, 'patches': 2, 
    'pitted_surface': 3, 'rolled-in_scale': 4, 'scratches': 5
}

class PerformanceMonitor:
    """Класс для мониторинга производительности этапов"""
    
    def __init__(self, stage_name):
        self.stage_name = stage_name
        self.start_time = None
        self.process = psutil.Process(os.getpid())
        self.peak_memory = 0
        
    def __enter__(self):
        self.start_time = time.time()
        tracemalloc.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        end_time = time.time()
        elapsed_time = end_time - self.start_time
        
        current_memory = self.process.memory_info().rss / 1024 / 1024
        peak_malloc = peak / 1024 / 1024
        
        performance_metrics[self.stage_name] = {
            'time': elapsed_time,
            'peak_memory': max(current_memory, peak_malloc)
        }
        
        performance_metrics['total']['time'] += elapsed_time
        performance_metrics['total']['peak_memory'] = max(
            performance_metrics['total']['peak_memory'],
            current_memory,
            peak_malloc
        )

# Глобальный словарь для хранения метрик производительности
performance_metrics = {
    'yolo_training': {'time': 0, 'peak_memory': 0},
    'yolo_testing': {'time': 0, 'peak_memory': 0},
    'lognnet_training': {'time': 0, 'peak_memory': 0},
    'lognnet_testing': {'time': 0, 'peak_memory': 0},
    'total': {'time': 0, 'peak_memory': 0}
}

def generate_W(num_rows_W: int, input_dim: int, Zn0: int,
                 Cint: int, Bint: int, Lint: int) -> np.ndarray:
    num_rows_W_int = int(num_rows_W)
    W = np.zeros((num_rows_W_int, input_dim))
    zn = Zn0
    for i in range(num_rows_W_int):
        for j in range(input_dim):
            zn = Cint - Bint * zn
            zn = zn % Lint
            W[i, j] = zn
    W = W / Lint - 0.5
    return W

def reservoir_multiplication(X, reservoir):
    return np.dot(X, reservoir.T)

def train_with_pseudo_inverse(X_train_scaled, y_train_encoded, X_test_scaled):
    X_train_with_bias = np.hstack([X_train_scaled, np.ones((X_train_scaled.shape[0], 1))])
    X_test_with_bias = np.hstack([X_test_scaled, np.ones((X_test_scaled.shape[0], 1))])
    X_pinv = np.linalg.pinv(X_train_with_bias)
    W_out = np.dot(X_pinv, y_train_encoded)
    y_pred_encoded = np.dot(X_test_with_bias, W_out)
    y_pred = np.argmax(y_pred_encoded, axis=1)
    return W_out, y_pred

def fit_lognnet(X, y, num_rows_W, Zn0=None, Cint=None, Bint=None, Lint=None, optimize_params=False):
    input_dim = X.shape[1]
    num_classes = len(np.unique(y))
    y_encoded = to_categorical(y, num_classes)
    
    if optimize_params:
        best_params, _ = optimize_lognnet_params(X, y_encoded, num_rows_W, input_dim)
        Zn0, Cint, Bint, Lint = best_params
    else:
        Zn0 = int(Zn0) if Zn0 else 383
        Cint = int(Cint) if Cint else 973
        Bint = int(Bint) if Bint else 749
        Lint = int(Lint) if Lint else 716
    
    reservoir = generate_W(
        num_rows_W=num_rows_W,
        input_dim=input_dim,
        Zn0=Zn0,
        Cint=Cint,
        Bint=Bint,
        Lint=Lint
    )
    
    X_res = reservoir_multiplication(X, reservoir)
    scaler = MinMaxScaler()
    X_res_scaled = scaler.fit_transform(X_res)
    W_out, _ = train_with_pseudo_inverse(X_res_scaled, y_encoded, X_res_scaled)
    
    return {
        'reservoir': reservoir,
        'scaler': scaler,
        'W_out': W_out,
        'Zn0': Zn0,
        'Cint': Cint,
        'Bint': Bint,
        'Lint': Lint
    }

def predict_lognnet(X, model):
    X_res = reservoir_multiplication(X, model['reservoir'])
    X_res_scaled = model['scaler'].transform(X_res)
    X_with_bias = np.hstack([X_res_scaled, np.ones((X_res_scaled.shape[0], 1))])
    y_pred_encoded = np.dot(X_with_bias, model['W_out'])
    return np.argmax(y_pred_encoded, axis=1)

def optimize_lognnet_params(X, y_encoded, num_rows_W, input_dim):
    X_train, X_val, y_train_enc, y_val_enc = train_test_split(
        X, y_encoded, test_size=0.2, random_state=RANDOM_SEED
    )
    y_val = np.argmax(y_val_enc, axis=1)
    lower_bounds = [0, 1, 1, 256]
    upper_bounds = [1023, 1023, 1023, 1024]

    def objective(params):
        Zn0, Cint, Bint, Lint = params
        reservoir = generate_W(
            num_rows_W=num_rows_W,
            input_dim=input_dim,
            Zn0=int(Zn0),
            Cint=int(Cint),
            Bint=int(Bint),
            Lint=int(Lint)
        )
        X_train_res = reservoir_multiplication(X_train, reservoir)
        X_val_res = reservoir_multiplication(X_val, reservoir)
        scaler_temp = MinMaxScaler()
        X_train_scaled = scaler_temp.fit_transform(X_train_res)
        X_val_scaled = scaler_temp.transform(X_val_res)
        _, y_pred = train_with_pseudo_inverse(X_train_scaled, y_train_enc, X_val_scaled)
        accuracy = accuracy_score(y_val, y_pred)
        return -accuracy
    
    best_params, best_accuracy = pso(
        objective, lower_bounds, upper_bounds,
        swarmsize=1, maxiter=1,
        omega=0.5, phip=2, phig=2,
        debug=False,
        minstep=1e-8,
        seed=RANDOM_SEED
    )
    
    return best_params, -best_accuracy

def extract_yolo_features(image_path, model, backbone):
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (640, 640))
    img = img.transpose(2, 0, 1) / 255.0
    img_tensor = torch.from_numpy(img).float().unsqueeze(0)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    with torch.no_grad():
        features = backbone(img_tensor.to(device))
        if len(features.shape) == 4:
            features = torch.mean(features, dim=[2, 3])
        return features[0].cpu().numpy()

def get_class_from_xml(xml_path):
    try:
        tree = ET.parse(xml_path)
        for obj in tree.findall('.//object'):
            name = obj.find('name').text
            if name in CLASSES:
                return CLASSES[name]
    except:
        pass
    return None

def get_class_from_filename(filename):
    name = Path(filename).stem.lower()
    for class_name, class_id in CLASSES.items():
        if class_name in name:
            return class_id
    return None

def load_dataset_features(dataset_path, model, backbone):
    base_path = Path(dataset_path)
    images_dir = base_path / 'images'
    
    features, labels = [], []
    class_folders = sorted([f for f in images_dir.iterdir() if f.is_dir()])
    
    for class_folder in class_folders:
        img_files = sorted(class_folder.glob('*.jpg'))
        for img_file in img_files:
            class_id = (get_class_from_xml(base_path / 'annotations' / f"{img_file.stem}.xml") or
                       get_class_from_filename(img_file))
            
            feat = extract_yolo_features(str(img_file), model, backbone)
            if feat is not None:
                features.append(feat)
                labels.append(class_id)
    
    return np.array(features), np.array(labels)

def init_yolo():
    """Инициализация YOLO модели"""
    model = YOLO('yolo11n.pt')
    model.model.eval()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    backbone = model.model.model[:10]
    return model, backbone

def main():
    DATASET_ROOT = os.path.join(SCRIPT_DIR, "..", "data")
    os.makedirs(os.path.join(SCRIPT_DIR, "..", "results"), exist_ok=True)
    
    # Инициализация YOLO
    model, backbone = init_yolo()
    
    # Этап 1: Предобработка обучающих данных
    with PerformanceMonitor('yolo_training'):
        X_train, y_train = load_dataset_features(f"{DATASET_ROOT}/train", model, backbone)
    
    # Этап 2: Предобработка тестовых данных
    with PerformanceMonitor('yolo_testing'):
        X_val, y_val = load_dataset_features(f"{DATASET_ROOT}/validation", model, backbone)
    
    # Эксперименты с разными размерностями
    all_results = []
    
    for num_rows in NUM_ROWS_LIST:
        # Сброс метрик для текущего эксперимента
        performance_metrics['lognnet_training'] = {'time': 0, 'peak_memory': 0}
        performance_metrics['lognnet_testing'] = {'time': 0, 'peak_memory': 0}
        performance_metrics['total']['time'] = 0
        performance_metrics['total']['peak_memory'] = 0
        
        # Этап 3: Обучение LognNet
        with PerformanceMonitor('lognnet_training'):
            lognnet_model = fit_lognnet(X_train, y_train, num_rows, optimize_params=False)
        
        # Этап 4: Тестирование LognNet
        with PerformanceMonitor('lognnet_testing'):
            y_train_pred = predict_lognnet(X_train, lognnet_model)
            y_test_pred = predict_lognnet(X_val, lognnet_model)
        
        # Метрики
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_val, y_test_pred)
        
        # Параметры в формате JSON
        parameters = {
            "Zn0": int(lognnet_model['Zn0']),
            "Cint": int(lognnet_model['Cint']),
            "Bint": int(lognnet_model['Bint']),
            "Lint": int(lognnet_model['Lint'])
        }
        
        # Сохранение всех полей
        all_results.append({
            "num_rows_W": num_rows,
            "train_accuracy": float(train_acc),
            "test_accuracy": float(test_acc),
            "yolo_training_time": performance_metrics['yolo_training']['time'],
            "yolo_testing_time": performance_metrics['yolo_testing']['time'],
            "lognnet_training_time": performance_metrics['lognnet_training']['time'],
            "lognnet_testing_time": performance_metrics['lognnet_testing']['time'],
            "total_time": performance_metrics['total']['time'],
            "yolo_training_peak_memory": performance_metrics['yolo_training']['peak_memory'],
            "yolo_testing_peak_memory": performance_metrics['yolo_testing']['peak_memory'],
            "lognnet_training_peak_memory": performance_metrics['lognnet_training']['peak_memory'],
            "lognnet_testing_peak_memory": performance_metrics['lognnet_testing']['peak_memory'],
            "total_peak_memory": performance_metrics['total']['peak_memory'],
            "parameters": json.dumps(parameters)
        })
        
        # Очистка памяти
        del lognnet_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Сохранение в формате Excel
    results_df = pd.DataFrame(all_results)
    results_path = os.path.join(SCRIPT_DIR, "..", "results", "pinv.xlsx")
    results_df.to_excel(results_path, index=False)

if __name__ == "__main__":
    main()