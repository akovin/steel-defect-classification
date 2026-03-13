import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# Определяем базовый путь относительно текущего скрипта
current_dir = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(current_dir, '..', 'results')
images_dir = os.path.join(current_dir, '..', 'images', 'pinv_sgd_pso-sgd')

# Создаем директорию для изображений, если она не существует
os.makedirs(images_dir, exist_ok=True)

# Чтение данных из Excel файлов с абсолютными путями
df_pinv = pd.read_excel(os.path.join(results_dir, 'pinv.xlsx'))
df_sgd = pd.read_excel(os.path.join(results_dir, 'sgd.xlsx'))
df_pso = pd.read_excel(os.path.join(results_dir, 'sgd_pso.xlsx'))

# Добавляем столбец с идентификатором метода
df_pinv['method'] = 'Pseudo-inverse'
df_sgd['method'] = 'SGD'
df_pso['method'] = 'SGD + PSO'

# Объединяем все данные
df_all = pd.concat([df_pinv, df_sgd, df_pso], ignore_index=True)

# Сортируем по num_rows_W для лучшей визуализации
df_pinv = df_pinv.sort_values('num_rows_W')
df_sgd = df_sgd.sort_values('num_rows_W')
df_pso = df_pso.sort_values('num_rows_W')

# Настройка стиля графиков
plt.style.use('seaborn-v0_8-darkgrid')
colors = {'Pseudo-inverse': 'blue', 'SGD': 'green', 'SGD + PSO': 'red'}
markers = {'Pseudo-inverse': 'o', 'SGD': 's', 'SGD + PSO': '^'}

# 1. График сравнения test_accuracy
plt.figure(figsize=(10, 6))
for method, df in [('Pseudo-inverse', df_pinv), ('SGD', df_sgd), ('SGD + PSO', df_pso)]:
    plt.plot(df['num_rows_W'], df['test_accuracy'], 
             marker=markers[method], color=colors[method], 
             label=method, linewidth=2, markersize=8)

plt.xlabel('output dimension', fontsize=15)
plt.ylabel('accuracy', fontsize=15)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
xticks_values = [0, 50, 100, 150, 200, 250]
plt.xticks(xticks_values)
plt.tight_layout()
plt.savefig(os.path.join(images_dir, 'comparison_test_accuracy.png'), dpi=300, bbox_inches='tight')
plt.show()

# 2. График сравнения total_time
plt.figure(figsize=(10, 6))
for method, df in [('Pseudo-inverse', df_pinv), ('SGD', df_sgd), ('SGD + PSO', df_pso)]:
    plt.plot(df['num_rows_W'], df['total_time'], 
             marker=markers[method], color=colors[method], 
             label=method, linewidth=2, markersize=8)

plt.xlabel('output dimension', fontsize=15)
plt.ylabel('Total Time (s) Yolo+LogNNet (training+testing)', fontsize=15)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
xticks_values = [0, 50, 100, 150, 200, 250]
plt.xticks(xticks_values)
plt.tight_layout()
plt.savefig(os.path.join(images_dir, 'comparison_total_time.png'), dpi=300, bbox_inches='tight')
plt.show()

# 3. График сравнения lognnet_training_time + lognnet_testing_time
plt.figure(figsize=(10, 6))
for method, df in [('Pseudo-inverse', df_pinv), ('SGD', df_sgd), ('SGD + PSO', df_pso)]:
    lognnet_total = df['lognnet_training_time'] + df['lognnet_testing_time']
    plt.plot(df['num_rows_W'], lognnet_total, 
             marker=markers[method], color=colors[method], 
             label=method, linewidth=2, markersize=8)

plt.xlabel('output dimension', fontsize=15)
plt.ylabel('Total Time (seconds) for LogNNET (training + testing)', fontsize=15)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
xticks_values = [0, 50, 100, 150, 200, 250]
plt.xticks(xticks_values)
plt.tight_layout()
plt.savefig(os.path.join(images_dir, 'comparison_lognnet_total_time.png'), dpi=300, bbox_inches='tight')
plt.show()

# 4. График сравнения lognnet_training_time
plt.figure(figsize=(10, 6))
for method, df in [('Pseudo-inverse', df_pinv), ('SGD', df_sgd), ('SGD + PSO', df_pso)]:
    plt.plot(df['num_rows_W'], df['lognnet_training_time'], 
             marker=markers[method], color=colors[method], 
             label=method, linewidth=2, markersize=8)

plt.xlabel('output dimension', fontsize=15)
plt.ylabel('Training Time (seconds) for LogNNET', fontsize=15)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
xticks_values = [0, 50, 100, 150, 200, 250]
plt.xticks(xticks_values)
# Используем логарифмическую шкалу для лучшей визуализации, так как значения сильно различаются
plt.yscale('log')
plt.tight_layout()
plt.savefig(os.path.join(images_dir, 'comparison_lognnet_training_time.png'), dpi=300, bbox_inches='tight')
plt.show()

# 5. График сравнения lognnet_testing_time
plt.figure(figsize=(10, 6))
for method, df in [('Pseudo-inverse', df_pinv), ('SGD', df_sgd), ('SGD + PSO', df_pso)]:
    plt.plot(df['num_rows_W'], df['lognnet_testing_time'], 
             marker=markers[method], color=colors[method], 
             label=method, linewidth=2, markersize=8)

plt.xlabel('output dimension', fontsize=15)
plt.ylabel('Testing Time (seconds) for LogNNET', fontsize=15)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
xticks_values = [0, 50, 100, 150, 200, 250]
plt.xticks(xticks_values)
plt.tight_layout()
plt.savefig(os.path.join(images_dir, 'comparison_lognnet_testing_time.png'), dpi=300, bbox_inches='tight')
plt.show()

# Создаем комбинированный график с несколькими подграфиками
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

metrics = [
    ('test_accuracy', 'Test Accuracy', False),
    ('total_time', 'Total Time (s)\nYolo+LogNNet (training+testing)', False),
    ('lognnet_training_time + lognnet_testing_time', 'LogNNET Total Time (s)\ntraining+testing', False),
    ('lognnet_training_time', 'LogNNET Training Time (s)', True),
    ('lognnet_testing_time', 'LogNNET Testing Time (s)', False)
]

for i, (metric, ylabel, use_log) in enumerate(metrics):
    ax = axes[i]
    for method, df in [('Pseudo-inverse', df_pinv), ('SGD', df_sgd), ('SGD + PSO', df_pso)]:
        if metric == 'lognnet_training_time + lognnet_testing_time':
            y_data = df['lognnet_training_time'] + df['lognnet_testing_time']
        else:
            y_data = df[metric]
        
        ax.plot(df['num_rows_W'], y_data, 
                marker=markers[method], color=colors[method], 
                label=method, linewidth=2, markersize=6)
    
    ax.set_xlabel('output dimension', fontsize=15)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(xticks_values)
    if use_log:
        ax.set_yscale('log')
    if i == 0:
        ax.legend(fontsize=12, loc='best')

# Убираем пустой 6-й подграфик
axes[5].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(images_dir, 'combined_comparison.png'), dpi=300, bbox_inches='tight')
plt.show()