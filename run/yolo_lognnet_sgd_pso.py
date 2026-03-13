import os
import numpy as np
import torch
import cv2
from ultralytics import YOLO
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import MLPClassifier
from pathlib import Path
import xml.etree.ElementTree as ET
import time
import tracemalloc
import psutil
from pyswarm import pso
import pandas as pd
import gc
import json
import random

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Установка глобальных seed для всех генераторов случайных чисел
GLOBAL_SEED = 42

def set_all_seeds(seed=GLOBAL_SEED):
    """Фиксация всех генераторов случайных чисел"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

# Устанавливаем seed при импорте
set_all_seeds()

# Глобальный словарь для хранения метрик производительности
performance_metrics = {
    'yolo_training': {'time': 0, 'peak_memory': 0, 'avg_memory': 0},
    'yolo_testing': {'time': 0, 'peak_memory': 0, 'avg_memory': 0},
    'lognnet_training': {'time': 0, 'peak_memory': 0, 'avg_memory': 0},
    'lognnet_testing': {'time': 0, 'peak_memory': 0, 'avg_memory': 0},
    'total': {'time': 0, 'peak_memory': 0}
}

class DetailedPerformanceMonitor:
    """Класс для детального мониторинга производительности этапов"""
    
    def __init__(self, stage_name):
        self.stage_name = stage_name
        self.start_time = None
        self.process = psutil.Process(os.getpid())
        self.memory_samples = []
        self.time_samples = []
        self.peak_memory = 0
        self.tracemalloc_snapshot = None
        
    def __enter__(self):
        """Начать мониторинг при входе в контекст"""
        self.start_time = time.time()
        tracemalloc.start()
        self.memory_samples = []
        self.time_samples = []
        self._record_sample()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Завершить мониторинг при выходе из контекста"""
        self._record_sample()
        
        # Получаем пиковую память от tracemalloc
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        end_time = time.time()
        elapsed_time = end_time - self.start_time
        
        # Вычисляем среднее использование памяти
        avg_memory = np.mean(self.memory_samples) if self.memory_samples else 0
        peak_memory_rss = max(self.memory_samples) if self.memory_samples else 0
        peak_malloc = peak / 1024 / 1024  # в MB
        
        # Сохраняем метрики
        performance_metrics[self.stage_name] = {
            'time': elapsed_time,
            'peak_memory': max(peak_memory_rss, peak_malloc),
            'avg_memory': avg_memory,
            'memory_samples': self.memory_samples,
            'time_samples': self.time_samples
        }
        
        # Обновляем общие метрики
        performance_metrics['total']['time'] += elapsed_time
        performance_metrics['total']['peak_memory'] = max(
            performance_metrics['total']['peak_memory'],
            peak_memory_rss,
            peak_malloc
        )
    
    def _record_sample(self):
        """Записать текущий семпл памяти"""
        if self.start_time:
            current_time = time.time() - self.start_time
            current_memory = self.process.memory_info().rss / 1024 / 1024  # MB
            self.memory_samples.append(current_memory)
            self.time_samples.append(current_time)
    
    def step(self, message=""):
        """Записать промежуточный шаг"""
        self._record_sample()

NUM_ROWS_LIST = [256, 191, 143, 107, 80, 59, 44, 33, 25, 19, 14, 10, 8, 6, 4, 3, 2, 1]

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
    X_new = np.dot(X, reservoir.T)
    return X_new

def create_lognnet_classifier(num_rows_W, Zn0=None, Cint=None, Bint=None, Lint=None,
                              mlp_hidden_layers=(100,), mlp_max_iter=1000, mlp_random_state=GLOBAL_SEED):
    return {
        'num_rows_W': num_rows_W,
        'Zn0': Zn0,
        'Cint': Cint,
        'Bint': Bint,
        'Lint': Lint,
        'reservoir': None,
        'scaler': MinMaxScaler(),
        'mlp': MLPClassifier(hidden_layer_sizes=mlp_hidden_layers,
                             max_iter=mlp_max_iter,
                             random_state=mlp_random_state),
        'input_dim': None,
        'num_classes': None,
        'pso_seed': GLOBAL_SEED
    }

def fit_lognnet(model, X, y, optimize_params=False, particles=1, iterations=1):
    model['input_dim'] = X.shape[1]
    model['num_classes'] = len(np.unique(y))
    
    if optimize_params:
        best_params, best_accuracy = _optimize_params(model, X, y, particles, iterations)
        model['Zn0'], model['Cint'], model['Bint'], model['Lint'] = best_params
    
    # Значения по умолчанию, если оптимизация не используется
    model['Zn0'] = int(model['Zn0']) if model['Zn0'] else 383
    model['Cint'] = int(model['Cint']) if model['Cint'] else 973
    model['Bint'] = int(model['Bint']) if model['Bint'] else 749
    model['Lint'] = int(model['Lint']) if model['Lint'] else 716
        
    model['reservoir'] = generate_W(
        num_rows_W=model['num_rows_W'],
        input_dim=model['input_dim'],
        Zn0=model['Zn0'],
        Cint=model['Cint'],
        Bint=model['Bint'],
        Lint=model['Lint']
    )
    
    # Преобразование через резервуар
    X_res = reservoir_multiplication(X, model['reservoir'])
    X_res_scaled = model['scaler'].fit_transform(X_res)
    
    # Обучение MLPClassifier (SGD)
    model['mlp'].fit(X_res_scaled, y)
    
    return model

def predict_lognnet(model, X):
    X_res = reservoir_multiplication(X, model['reservoir'])
    X_res_scaled = model['scaler'].transform(X_res)
    y_pred = model['mlp'].predict(X_res_scaled)
    return y_pred

def _optimize_params(model, X, y, particles, iterations):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=GLOBAL_SEED
    )
    
    lower_bounds = [0, 1, 1, 256]
    upper_bounds = [1023, 1023, 1023, 1024]

    def objective(params):
        Zn0, Cint, Bint, Lint = params
        reservoir = generate_W(
            num_rows_W=model['num_rows_W'],
            input_dim=model['input_dim'],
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
        
        mlp_temp = MLPClassifier(hidden_layer_sizes=model['mlp'].hidden_layer_sizes,
                                 max_iter=model['mlp'].max_iter,
                                 random_state=GLOBAL_SEED)
        mlp_temp.fit(X_train_scaled, y_train)
        y_pred = mlp_temp.predict(X_val_scaled)
        
        accuracy = accuracy_score(y_val, y_pred)
        return -accuracy
    
    np.random.seed(model['pso_seed'])
    
    best_params, best_accuracy = pso(
        objective, lower_bounds, upper_bounds,
        swarmsize=particles, maxiter=iterations,
        omega=0.5, phip=2, phig=2,
        debug=False,
        minstep=1e-8
    )
    
    return best_params, -best_accuracy

def load_yolo_feature_extractor(model_name='yolo11n.pt'):
    with DetailedPerformanceMonitor('yolo_training') as monitor:
        model = YOLO(model_name)
        model.model.eval()
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model.to(device)
        backbone = model.model.model[:10]
        monitor.step("YOLO модель загружена")
    
    return {
        'model': model,
        'backbone': backbone,
        'device': device
    }

def extract_features(extractor, image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None
        
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_tensor = _preprocess(img, extractor['device'])
    
    with torch.no_grad():
        features = extractor['backbone'](img_tensor.to(extractor['device']))
        if len(features.shape) == 4:
            features = torch.mean(features, dim=[2, 3])
        
        return features[0].cpu().numpy()  # (256,)

def _preprocess(img, device):
    img = cv2.resize(img, (640, 640))
    img = img.transpose(2, 0, 1) / 255.0
    return torch.from_numpy(img).float().unsqueeze(0)

class NEUDatasetLoader:
    CLASSES = {
        'crazing': 0, 'inclusion': 1, 'patches': 2, 
        'pitted_surface': 3, 'rolled-in_scale': 4, 'scratches': 5
    }
    
    @staticmethod
    def get_class_from_xml(xml_path):
        try:
            tree = ET.parse(xml_path)
            for obj in tree.findall('.//object'):
                name = obj.find('name').text
                if name in NEUDatasetLoader.CLASSES:
                    return NEUDatasetLoader.CLASSES[name]
        except:
            pass
        return None
    
    @staticmethod
    def get_class_from_filename(filename):
        name = Path(filename).stem.lower()
        for class_name, class_id in NEUDatasetLoader.CLASSES.items():
            if class_name in name:
                return class_id
        return None
    
    @staticmethod
    def load_dataset_features(dataset_path, extractor, split='train'):
        base_path = Path(dataset_path)
        images_dir = base_path / 'images'
        
        features, labels = [], []
        
        class_folders = sorted([f for f in images_dir.iterdir() if f.is_dir()])
        
        for class_folder in class_folders:
            img_files = sorted(class_folder.glob('*.jpg'))
            
            for img_file in img_files:
                class_id = (NEUDatasetLoader.get_class_from_xml(base_path / 'annotations' / f"{img_file.stem}.xml") or
                           NEUDatasetLoader.get_class_from_filename(img_file))
                    
                feat = extract_features(extractor, str(img_file))
                if feat is not None:
                    features.append(feat)
                    labels.append(class_id)
        
        return np.array(features), np.array(labels)

def main():
    DATASET_ROOT = os.path.join(SCRIPT_DIR, "..", "data")
    os.makedirs(os.path.join(SCRIPT_DIR, "..", "results"), exist_ok=True)
    
    set_all_seeds(GLOBAL_SEED)
    
    extractor = load_yolo_feature_extractor('yolo11n.pt')
    
    # Этап 1: Предобработка обучающих данных
    with DetailedPerformanceMonitor('yolo_training') as monitor:
        X_train, y_train = NEUDatasetLoader.load_dataset_features(f"{DATASET_ROOT}/train", extractor, 'train')
        monitor.step("Обучающие данные обработаны")
    
    # Этап 2: Предобработка тестовых данных
    with DetailedPerformanceMonitor('yolo_testing') as monitor:
        X_val, y_val = NEUDatasetLoader.load_dataset_features(f"{DATASET_ROOT}/validation", extractor, 'val')
        monitor.step("Валидационные данные обработаны")
    
    # Словарь для хранения результатов всех экспериментов
    all_results = []
    
    # Цикл по всем размерностям
    for num_rows in NUM_ROWS_LIST:
        # Этап 3: Обучение LognNet с оптимизацией параметров
        with DetailedPerformanceMonitor('lognnet_training') as monitor:
            lognnet = create_lognnet_classifier(
                num_rows, 
                mlp_hidden_layers=(100,),
                mlp_max_iter=1000,
                mlp_random_state=GLOBAL_SEED
            )
            lognnet = fit_lognnet(lognnet, X_train, y_train, optimize_params=True, particles=10, iterations=10)
            monitor.step("Модель LognNet обучена")
        
        # Этап 4: Тестирование LognNet
        with DetailedPerformanceMonitor('lognnet_testing') as monitor:
            y_train_pred = predict_lognnet(lognnet, X_train)
            y_test_pred = predict_lognnet(lognnet, X_val)
            monitor.step("Предсказания выполнены")
        
        # Метрики
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_val, y_test_pred)
        
        # Собираем все метрики для текущего эксперимента
        result = {
            "num_rows_W": num_rows,
            "train_accuracy": float(train_acc),
            "test_accuracy": float(test_acc),
            
            # Время выполнения по этапам
            "yolo_training_time": performance_metrics['yolo_training']['time'],
            "yolo_testing_time": performance_metrics['yolo_testing']['time'],
            "lognnet_training_time": performance_metrics['lognnet_training']['time'],
            "lognnet_testing_time": performance_metrics['lognnet_testing']['time'],
            "total_time": performance_metrics['total']['time'],
            
            # Пиковая память по этапам
            "yolo_training_peak_memory": performance_metrics['yolo_training']['peak_memory'],
            "yolo_testing_peak_memory": performance_metrics['yolo_testing']['peak_memory'],
            "lognnet_training_peak_memory": performance_metrics['lognnet_training']['peak_memory'],
            "lognnet_testing_peak_memory": performance_metrics['lognnet_testing']['peak_memory'],
            "total_peak_memory": performance_metrics['total']['peak_memory'],
            
            # Параметры модели в формате JSON
            "parameters": json.dumps({
                "Zn0": lognnet['Zn0'],
                "Cint": lognnet['Cint'],
                "Bint": lognnet['Bint'],
                "Lint": lognnet['Lint']
            })
        }
        all_results.append(result)
        
        # Очистка памяти
        del lognnet
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Создаем DataFrame с результатами
    results_df = pd.DataFrame(all_results)
    
    results_path = os.path.join(SCRIPT_DIR, "..", "results", "sgd_pso.xlsx")
    results_df.to_excel(results_path, index=False)

if __name__ == "__main__":
    main()