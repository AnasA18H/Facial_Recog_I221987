# Facial Expression Recognition: Categorical and Continuous Emotion Analysis

A comprehensive deep learning system for facial expression recognition that predicts both categorical emotions and continuous valence/arousal values using multiple CNN architectures.

## 🎯 Project Overview

This project implements a multi-task CNN system that simultaneously:
- **Classifies emotions** into 8 categories (Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger, Contempt)
- **Predicts continuous values** for Valence and Arousal in the range [-1, +1]

## 🏗️ Architecture

The system uses a multi-task learning approach with:
- **Base CNN architectures**: VGG16, ResNet50, EfficientNetB0
- **Shared feature extraction** layers
- **Task-specific heads** for emotion classification and regression
- **Comprehensive evaluation metrics** for both tasks

## 📊 Evaluation Metrics

### Categorical Classification
- **Accuracy**: Overall classification accuracy
- **F1-Score**: Weighted F1-score across all classes
- **Cohen's Kappa**: Statistical measure of agreement
- **Krippendorff's Alpha**: Statistical measure of reliability
- **AUC**: Area under ROC curve
- **AUC-PR**: Area under Precision-Recall curve

### Continuous Regression
- **RMSE**: Root Mean Square Error
- **Correlation**: Pearson correlation coefficient
- **SAGR**: Sign Agreement Metric (penalizes incorrect sign)
- **CCC**: Concordance Correlation Coefficient

## 📁 Dataset Requirements

### Directory Structure
```
your_dataset/
├── images/                 # Face images (224x224 RGB)
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
├── train_annotations.npy   # Training annotations
└── test_annotations.npy    # Test annotations (optional)
```

### Image Format
- **Size**: 224x224 pixels
- **Format**: RGB color images
- **Extensions**: .jpg or .png

### Annotation Format (.npy files)
Each entry in the .npy file should contain semicolon-separated values:
```
expression_id;valence_value;arousal_value;landmark_coordinates
```

**Example:**
```
1;-0.5;0.8;x1 y1,x2 y2,x3 y3,...
```

Where:
- `expression_id`: Integer (0-7) representing emotion class
  - 0: Neutral, 1: Happy, 2: Sad, 3: Surprise
  - 4: Fear, 5: Disgust, 6: Anger, 7: Contempt
- `valence_value`: Float [-1, +1] (positive/pleasant to negative/unpleasant)
- `arousal_value`: Float [-1, +1] (calm/soothing to exciting/agitating)
- `landmark_coordinates`: 68 facial landmark points (optional)

### Invalid Data Handling
- Entries with valence or arousal = -2 are filtered out (represents "Uncertain" or "No-face" categories)
- The system automatically handles missing landmark data

## 🚀 Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Your Dataset
1. Place your images in the `images/` folder
2. Create your annotation files in the specified format
3. Update the data paths in the notebook

### 3. Run the Experiment
```python
# Update these paths in the notebook
DATA_PATH = "path/to/your/dataset"
TRAIN_ANNOTATIONS = "train_annotations.npy"
IMAGE_DIR = "images"

# Uncomment the actual dataset loading section
# Comment out the sample data generation
```

### 4. View Results
The notebook will generate:
- Training history plots for each architecture
- Comprehensive comparison charts
- Detailed performance metrics table
- Best performing model recommendations

## 🔧 Configuration

### Model Parameters
- **Input Shape**: (224, 224, 3)
- **Number of Classes**: 8 emotions
- **Dropout Rate**: 0.5 (configurable)
- **Dense Units**: 512 (configurable)

### Training Parameters
- **Batch Size**: 32 (configurable)
- **Epochs**: 50 (configurable)
- **Learning Rate**: 0.001
- **Validation Split**: 0.2

### Data Augmentation
- Rotation: ±15 degrees
- Width/Height Shift: 0.1
- Horizontal Flip: True
- Zoom: 0.1
- Brightness: [0.8, 1.2]

## 📈 Expected Results

The system provides comprehensive comparison across:
- **Performance Metrics**: Accuracy, F1-Score, RMSE, Correlation
- **Training Efficiency**: Training time comparison
- **Architecture Analysis**: Parameter count and complexity

## 🛠️ Customization

### Adding New Architectures
```python
# In MultiTaskCNN.get_base_model()
elif self.base_model_name.lower() == 'your_architecture':
    base_model = YourArchitecture(
        weights='imagenet',
        include_top=False,
        input_shape=self.input_shape
    )
```

### Modifying Loss Weights
```python
# In MultiTaskCNN.compile_model()
loss_weights = {
    'emotion_output': 1.0,      # Emotion classification weight
    'valence_output': 0.5,      # Valence regression weight
    'arousal_output': 0.5       # Arousal regression weight
}
```

## 📝 Output Files

The system generates:
- **Model checkpoints**: `models/{architecture}_best.h5`
- **Training plots**: Comprehensive visualization of training progress
- **Comparison charts**: Performance comparison across architectures
- **Evaluation reports**: Detailed metrics for each model

## 🎓 Educational Value

This project demonstrates:
- **Multi-task learning** in computer vision
- **Transfer learning** with pre-trained models
- **Comprehensive evaluation** methodologies
- **Modular code design** for reproducibility
- **Best practices** in deep learning pipelines

## 📚 References

- Dimensional model of affect (Valence-Arousal space)
- CNN architectures: VGG, ResNet, EfficientNet
- Multi-task learning for facial expression recognition
- Comprehensive evaluation metrics for emotion analysis

## 🤝 Contributing

This is an educational project demonstrating facial expression recognition. Feel free to:
- Add new CNN architectures
- Implement additional evaluation metrics
- Improve data augmentation strategies
- Enhance visualization capabilities

## 📄 License

This project is for educational purposes. Please cite appropriately if used in research.
