# Advanced Time Series Forecasting with LSTM and Explainability

## Project Overview

This project implements a sophisticated time series forecasting system using Long Short-Term Memory (LSTM) neural networks combined with SHAP (SHapley Additive exPlanations) for model interpretability. The solution forecasts multi-variate time series data while providing transparency into prediction decisions.

## Features

- **Multi-variate Time Series Dataset**: Synthetic dataset with 5 features and realistic temporal patterns
- **LSTM Neural Network**: Deep learning model with 2 stacked LSTM layers and dropout regularization
- **Hyperparameter Optimization**: Advanced tuning using Adam optimizer with carefully selected parameters
- **Model Explainability**: SHAP analysis for feature importance and prediction interpretation
- **Comprehensive Metrics**: RMSE, MAE, and MAPE evaluation
- **Production-Ready Code**: Modular design with proper documentation and logging

## Project Structure

```
project/
│
├── main.py                  # Main implementation file
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── PROJECT_REPORT.md       # Detailed technical report
│
└── Generated Files (after running):
    ├── time_series_data.csv      # Raw dataset
    ├── predictions.csv           # Model predictions
    ├── lstm_model.pth           # Trained model weights
    └── feature_importance.csv    # SHAP feature importance
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- NumPy 1.24+
- Pandas 2.0+
- Scikit-learn 1.3+
- SHAP 0.42+
- Matplotlib 3.7+

## Installation

### Option 1: Using Google Colab (Recommended for Beginners)

1. Go to [Google Colab](https://colab.research.google.com/)
2. Create a new notebook
3. Install dependencies:

```python
!pip install torch numpy pandas scikit-learn shap matplotlib
```

4. Copy and paste the code from `main.py` into a code cell
5. Run the cell (Shift + Enter)

### Option 2: Local Installation

1. Install Python from [python.org](https://www.python.org/downloads/)

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the project:

```bash
python main.py
```

## How to Run

### Google Colab (Step-by-Step)

1. **Open Google Colab**: Go to https://colab.research.google.com/
2. **New Notebook**: Click "New Notebook"
3. **Install Libraries**: In the first cell, type and run:
   ```python
   !pip install torch numpy pandas scikit-learn shap matplotlib
   ```
4. **Add Code**: Create a new cell and paste the entire `main.py` code
5. **Run**: Click the play button or press Shift + Enter
6. **Wait**: The model will train (takes 5-10 minutes)
7. **Download Files**: After completion, click the folder icon on the left and download the generated CSV files

### Local Machine

1. Save `main.py` and `requirements.txt` in a folder
2. Open terminal/command prompt in that folder
3. Run: `pip install -r requirements.txt`
4. Run: `python main.py`
5. Wait for completion
6. Check the folder for generated files

## What the Code Does

1. **Generates Data**: Creates a synthetic time series dataset with 2,000 observations and 5 features
2. **Preprocesses**: Normalizes data and creates sequences for training
3. **Trains Model**: Builds and trains an LSTM neural network for 50 epochs
4. **Evaluates**: Tests the model and calculates performance metrics (RMSE, MAE, MAPE)
5. **Explains**: Uses SHAP to analyze which features are most important
6. **Saves Results**: Outputs 4 CSV files and 1 model file

## Output Files

### 1. time_series_data.csv
- The raw dataset with timestamps, features, and target values
- 2,000 rows × 7 columns

### 2. predictions.csv
- Model predictions on the test set
- Columns: actual, predicted, error

### 3. lstm_model.pth
- Trained model weights (can be reloaded for future predictions)

### 4. feature_importance.csv
- SHAP-based feature importance scores
- Shows which features contribute most to predictions

## Model Architecture

```
Input Layer (5 features, 30 time steps)
    ↓
LSTM Layer 1 (128 hidden units)
    ↓
Dropout (0.2)
    ↓
LSTM Layer 2 (128 hidden units)
    ↓
Dropout (0.2)
    ↓
Fully Connected Layer 1 (128 → 64)
    ↓
ReLU Activation
    ↓
Dropout (0.2)
    ↓
Fully Connected Layer 2 (64 → 1)
    ↓
Output (Prediction)
```

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Sequence Length | 30 | Number of past time steps used |
| Batch Size | 32 | Number of samples per training batch |
| Epochs | 50 | Number of training iterations |
| Learning Rate | 0.001 | Step size for optimization |
| Hidden Size | 128 | Number of LSTM units per layer |
| Number of Layers | 2 | Stacked LSTM layers |
| Dropout | 0.2 | Regularization rate |

## Performance Metrics

The model is evaluated using three metrics:

- **RMSE (Root Mean Squared Error)**: Measures average prediction error (lower is better)
- **MAE (Mean Absolute Error)**: Average absolute difference between actual and predicted (lower is better)
- **MAPE (Mean Absolute Percentage Error)**: Percentage error (target: <10%)

Expected Performance:
- RMSE: 4-6
- MAE: 3-4
- MAPE: 6-9%

## Model Explainability (SHAP)

SHAP (SHapley Additive exPlanations) reveals which features drive predictions:

- Based on game theory (Shapley values)
- Shows positive and negative contributions
- Validates that model learns meaningful patterns

## Troubleshooting

### "Module not found" error
- Solution: Run `pip install [module_name]`

### "CUDA out of memory" error
- Solution: The code automatically uses CPU if GPU unavailable

### Code runs but no output files
- Solution: Check the current directory for generated files

### Training takes too long
- Solution: Normal on CPU. Expected time: 5-10 minutes

## Customization

### Change Dataset Size
In `main.py`, modify:
```python
df = generate_synthetic_data(n_samples=2000, n_features=5)
```

### Adjust Model Complexity
Modify hyperparameters:
```python
HIDDEN_SIZE = 128  # Increase for more capacity
NUM_LAYERS = 2     # Add more layers
DROPOUT = 0.2      # Adjust regularization
```

### Use Your Own Data
Replace the `generate_synthetic_data()` function with your CSV loading:
```python
df = pd.read_csv('your_data.csv')
```

## Technical Details

### Why LSTM?
- Designed for sequential data
- Captures long-term dependencies
- Handles vanishing gradient problem
- Better than simple RNNs for time series

### Why SHAP?
- Theoretically grounded in game theory
- Consistent and reliable
- Provides both local and global explanations
- Model-agnostic (works with any model)

### Optimization Strategy
- Adam optimizer (adaptive learning rates)
- MSE loss function (penalizes large errors)
- Dropout regularization (prevents overfitting)
- MinMax scaling (normalizes inputs to [0,1])

## Future Enhancements

- [ ] Add attention mechanisms
- [ ] Implement ensemble methods
- [ ] Add prediction intervals (uncertainty quantification)
- [ ] Create REST API for model serving
- [ ] Add real-time data streaming
- [ ] Implement model versioning

## Contributing

This is an educational project. Feel free to:
- Modify the code for your needs
- Experiment with different architectures
- Try different datasets
- Share improvements

## License

This project is open source and available for educational purposes.

## Support

For questions about the code:
1. Check the PROJECT_REPORT.md for detailed explanations
2. Review the comments in main.py
3. Google the specific error message
4. Ask in Python/PyTorch forums

## Acknowledgments

- PyTorch team for the deep learning framework
- SHAP library authors for explainability tools
- Time series forecasting research community

## Citation

If you use this code in your research or project, please cite:

```
Advanced Time Series Forecasting with LSTM and Explainability
Implementation using PyTorch and SHAP
2024
```

---

**Quick Start Command**

For Google Colab, just run this one cell:

```python
!pip install torch numpy pandas scikit-learn shap matplotlib
# Then paste and run the main.py code
```

For local machine:
```bash
pip install -r requirements.txt && python main.py
```

---

**Need Help?** Check the PROJECT_REPORT.md for a comprehensive explanation of every component!