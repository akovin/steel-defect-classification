# Efficient Training of LogNNet Neural Network Using Moore-Penrose Pseudoinverse: A Case Study in Rolled Steel Surface Defect Classification

This study presents a novel approach to training the LogNNet reservoir neural network using the Moore-Penrose pseudoinverse (pinv) within a hybrid YOLO+LogNNet architecture. The method is compared with standard stochastic gradient descent (SGD) and SGD with reservoir hyperparameter optimization using particle swarm optimization (SGD-PSO) for the task of rolled steel surface defect classification (NEU Surface Defect Dataset).

## Key Findings  
- **Accuracy**: The pinv method achieves comparable or higher classification accuracy for reservoir output dimensions P ≥ 59 (peak 99.17% at P=80). At very small dimensions (P ≤ 10), pinv accuracy is lower due to numerical instability.

- **Training Speed**: The pinv approach is dramatically faster: 10–100 times faster than sgd, 2000–100000 times faster than sgd_pso.

- **Practical Significance**: Eliminating expensive PSO optimization enables LogNNet training directly on target low-power devices (Edge devices), whereas previously it was limited to server environments.

## Repository Structure
├── data/  # NEU dataset  
├── results/                         # Resulting Excel files  
│   ├── pinv.xlsx  
│   ├── sgd.xlsx  
│   └── sgd_pso.xlsx  
├── images/  # Resulting plots  
│   ├── pinv_sgd   
│   ├── pinv_sgd_pso-sgd   
├── run/                             # Running scripts   
│   ├── yolo_lognnet_pinv.py  
│   ├── yolo_lognnet_sgd.py  
│   ├── yolo_lognnet_sgd_pso.py  
├── visualize/                             # Visualize scripts  
│   ├── 5_plots_(pinv_sgd).py   
│   └── 5_plots_(pinv_sgd_pso-sgd).py    
├── README_env.md                        # Create environment instruction  
└── requirements.txt                  # Python dependencies  

## Reproducing Experiments

### 1. Clone the repository
`git clone \<steel-defect-classification\>`  
`cd \<steel-defect-classification\>`

### 2. Create and activate a Conda virtual environment with Python 3.11
`conda create -n steel-defect-classification python=3.11 -y`
`conda activate steel-defect-classification`

### 3. Install PyTorch (version for CUDA 12.8 or CPU)
### For CUDA 12.8 (recommended for GPU):
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
### For CPU (if no GPU is available):
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

### 4. Install remaining dependencies
`pip install -r requirements.txt`

## Running Experiments
All scripts with methods are suited in ./run directory. Results are saved to the ./results directory in Excel format.

### Experiment 1: LogNNet Training with Pseudoinverse (Pinv)

`python ./run/yolo_lognnet_pinv.py`  
Result: ../results/pinv.xlsx

### Experiment 2: LogNNet Training with SGD (fixed generator parameters)

`python ./run/yolo_lognnet_sgd.py`  
Result: ../results/sgd.xlsx

### Experiment 3: LogNNet Training with SGD + PSO (generator parameter optimization)

`python ./run/yolo_lognnet_sgd_pso.py`  
Result: ../results/sgd_pso.xlsx

## Visualizing Results
To generate the plots presented in this paper, run the scripts from the ./visualize folder after all experiments have completed. The plots will be saved to ../images/pinv_sgd/ and ../images/pinv_sgd_pso-sgd/

`python ./visualize/5_plots_(pinv_sgd).py`  
`python ./visualize/5_plots_(pinv_sgd_pso-sgd).py`

## Citation
If you use this code or results in your work, please cite the paper:

Kovin, A. (2026). Efficient Training of LogNNet Neural Network Using Moore-Penrose Pseudoinverse: A Case Study in Rolled Steel Surface Defect Classification.

## Contact
Anton Kovin: akovin@list.ru

Petrozavodsk State University (PetrSU)