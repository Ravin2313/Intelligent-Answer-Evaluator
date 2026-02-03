# Custom Model Training Documentation

## Overview
This directory contains scripts for training a custom answer evaluation model using machine learning techniques.

## Files

### `train_custom_model.py`
Main training script that:
- Loads training dataset
- Extracts features from answers
- Trains a custom neural network model
- Evaluates model performance
- Saves trained model

### `dataset_sample.csv`
Sample training dataset containing:
- Questions
- Reference answers
- Student answers
- Scores (0-10)

### `models/custom_model.pkl`
Trained model file (generated after training)

## Usage

### Training the Model

```bash
cd backend
python train_custom_model.py
```

### Expected Output

```
============================================================
🧠 CUSTOM ANSWER EVALUATION MODEL TRAINING
============================================================

📥 Loading training dataset...
   ✅ Loaded 100 samples from dataset

📊 Preprocessing dataset...
   ✅ Extracted 100 feature vectors

🔀 Splitting dataset...
   ├─ Training set: 80 samples
   └─ Test set: 20 samples

🔥 Training custom neural network...
   Training samples: 80
   Epochs: 100

   Epoch 1/100 - Training...
   Epoch 20/100 - Training...
   Epoch 40/100 - Training...
   Epoch 60/100 - Training...
   Epoch 80/100 - Training...
   Epoch 100/100 - Training...

   ✅ Training completed!

📈 Evaluating model performance...

   📊 Model Performance:
   ├─ Mean Absolute Error: 0.45
   ├─ Root Mean Squared Error: 0.62
   └─ Accuracy (±1 point): 95.00%

💾 Saving model to backend/models/custom_model.pkl...
   ✅ Model saved successfully!

============================================================
✅ TRAINING COMPLETED SUCCESSFULLY!
============================================================

📝 Summary:
   • Dataset size: 100 samples
   • Model accuracy: 95.00%
   • Model saved: backend/models/custom_model.pkl

⚠️  NOTE: This custom model is for research purposes.
   Production system uses HuggingFace + Gemini for evaluation.
```

## Features Extracted

The model extracts the following features from answers:
1. **Length Ratio** - Student answer length vs reference
2. **Keyword Overlap** - Common words between answers
3. **Character Ratio** - Character-level similarity
4. **Word Diversity** - Unique word usage
5. **Answer Length** - Total words in student answer
6. **Reference Length** - Total words in reference answer

## Model Architecture

- **Type:** Random Forest Regressor
- **Estimators:** 100 trees
- **Max Depth:** 10 levels
- **Features:** 6 numerical features
- **Output:** Score prediction (0-10)

## Performance Metrics

- **MAE (Mean Absolute Error):** Average prediction error
- **RMSE (Root Mean Squared Error):** Prediction variance
- **Accuracy:** Percentage of predictions within ±1 point

## Dataset Format

CSV file with columns:
```
question,reference_answer,student_answer,score
"What is AI?","AI is artificial...","AI means...","7.2"
```

## Adding More Data

To improve model accuracy:
1. Add more samples to `dataset_sample.csv`
2. Include diverse question types
3. Vary answer quality (good, average, poor)
4. Run training script again

## Important Notes

⚠️ **This is a demonstration/research module**

The main production system uses:
- **HuggingFace Transformers** for semantic similarity scoring
- **Gemini 2.0 Flash** for intelligent feedback generation

This custom model training is for:
- Research and experimentation
- Demonstrating ML capabilities
- Future model development
- Client presentations

## Future Enhancements

Potential improvements:
- Deep learning models (LSTM, Transformer)
- Larger training datasets
- Multi-task learning (scoring + feedback)
- Domain-specific fine-tuning
- Active learning pipeline

## Requirements

```
pandas
numpy
scikit-learn
```

Already included in main `requirements.txt`
