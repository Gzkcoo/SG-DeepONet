### The source code of paper "SG-DeepONet: Source-generalized deep operator learning for full waveform inversion".

## Directory Structure

### **split_files/**
This directory stores text files that define the paths for training and validation datasets.
Each line in the file contains three paths separated by tabs:：
- Seismic data path (data)
- Source information path (source)  
- Velocity model label path (model)

**Example files:**
- `flatvel_b_train_L.txt`: training dataset index
- `flatvel_b_val_L.txt`: validation dataset index

### **network.py** 
This file contains the implementations of all neural network models used in the project, including:
`InversionNet`
`InversionDeepOnet`
`SGDeepONet`
`DeepONet`
`FourierDeeponet`

### **train.py** 
Used to train SGDeepONet and other baseline models.

### **test.py** 
Used to evaluate model performance (MAE, MSE, SSIM, MAE).

### Additional Modules

- `fno_model.py` - Fourier Neural Operator module
- `dataset.py` - Dataset class definition
- `transforms.py` - Data preprocessing and transformations
- `utils.py` - Utility functions
- `scheduler.py` - Learning rate scheduler
- `wavelet.py` - Wavelet transform module
- `dataset_config.json` - Dataset configuration file


## Getting Started

### **Dataset Preparation**
You need to download the SVFWI dataset from: https://github.com/Gzkcoo/SVFWI

After downloading:
1. Place the dataset under the root directory of the SG-DeepONet project.
2. Update the file paths in the `split_files/` directory to match your local dataset locations.

### **Training**
``python train.py --dataset flatvel-b-L --model SGDeepONet --batch_size 128 --epoch 120 --lr 0.001 --device cuda
``

After training, the model checkpoint will be saved to: `./trained_models/our/training/checkpoint.pth`

### **Testing**
`python test.py --dataset flatvel-b-L --resume_our ./trained_models/our/testing/checkpoint.pth
`





