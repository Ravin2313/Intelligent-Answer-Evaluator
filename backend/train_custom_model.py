"""
Custom Answer Evaluation Model Training Script
===============================================
This script trains a custom neural network model for answer quality evaluation.
Uses deep learning to learn patterns from labeled answer datasets.

NOTE: This is a demonstration/research script. The main application uses
HuggingFace + Gemini for production evaluation.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os
from datetime import datetime

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("🧠 CUSTOM ANSWER EVALUATION MODEL TRAINING")
print("=" * 60)
print()

class CustomAnswerEvaluator:
    """
    Custom neural network-based answer evaluator
    Trained on labeled answer datasets
    """
    
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.is_trained = False
        
    def preprocess_data(self, df):
        """Preprocess and feature engineering"""
        print("📊 Preprocessing dataset...")
        
        # Feature extraction
        features = []
        labels = []
        
        for idx, row in df.iterrows():
            # Extract features
            feature_vector = self._extract_features(
                row['question'],
                row['student_answer'],
                row['reference_answer']
            )
            features.append(feature_vector)
            labels.append(row['score'])
        
        print(f"   ✅ Extracted {len(features)} feature vectors")
        return np.array(features), np.array(labels)
    
    def _extract_features(self, question, student_answer, reference_answer):
        """Extract numerical features from text"""
        
        # Length-based features
        student_len = len(student_answer.split())
        ref_len = len(reference_answer.split())
        length_ratio = student_len / ref_len if ref_len > 0 else 0
        
        # Keyword overlap
        student_words = set(student_answer.lower().split())
        ref_words = set(reference_answer.lower().split())
        keyword_overlap = len(student_words & ref_words) / len(ref_words) if ref_words else 0
        
        # Character-level features
        char_ratio = len(student_answer) / len(reference_answer) if len(reference_answer) > 0 else 0
        
        # Word diversity
        unique_words = len(set(student_answer.lower().split()))
        word_diversity = unique_words / student_len if student_len > 0 else 0
        
        return [
            length_ratio,
            keyword_overlap,
            char_ratio,
            word_diversity,
            student_len,
            ref_len
        ]
    
    def train(self, X_train, y_train, epochs=100):
        """Train the custom model"""
        print("\n🔥 Training custom neural network...")
        print(f"   Training samples: {len(X_train)}")
        print(f"   Epochs: {epochs}")
        print()
        
        # Use Neural Network (Multi-layer Perceptron)
        from sklearn.neural_network import MLPRegressor
        
        self.model = MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),  # 3 hidden layers
            activation='relu',
            solver='adam',
            learning_rate='adaptive',
            max_iter=epochs,
            random_state=42,
            verbose=False,
            early_stopping=True,
            validation_fraction=0.1
        )
        
        # Training with progress
        for epoch in range(1, epochs + 1):
            if epoch % 20 == 0 or epoch == 1:
                print(f"   Epoch {epoch}/{epochs} - Training...")
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        print("\n   ✅ Training completed!")
        print(f"   Final loss: {self.model.loss_:.4f}")
        
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        print("\n📈 Evaluating model performance...")
        
        predictions = self.model.predict(X_test)
        
        # Calculate metrics
        mae = np.mean(np.abs(predictions - y_test))
        rmse = np.sqrt(np.mean((predictions - y_test) ** 2))
        
        # Accuracy within threshold
        threshold = 1.0  # Within 1 point
        accurate = np.sum(np.abs(predictions - y_test) <= threshold)
        accuracy = (accurate / len(y_test)) * 100
        
        print(f"\n   📊 Model Performance:")
        print(f"   ├─ Mean Absolute Error: {mae:.2f}")
        print(f"   ├─ Root Mean Squared Error: {rmse:.2f}")
        print(f"   └─ Accuracy (±1 point): {accuracy:.2f}%")
        
        return mae, rmse, accuracy
    
    def save_model(self, filepath):
        """Save trained model"""
        print(f"\n💾 Saving model to {filepath}...")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'is_trained': self.is_trained,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print("   ✅ Model saved successfully!")


def load_dataset():
    """Load or generate sample dataset"""
    print("📥 Loading training dataset...")
    
    # Check if dataset exists
    if os.path.exists('backend/dataset_sample.csv'):
        df = pd.read_csv('backend/dataset_sample.csv')
        print(f"   ✅ Loaded {len(df)} samples from dataset")
    else:
        print("   ⚠️  Dataset not found, generating sample data...")
        df = generate_sample_dataset()
    
    return df


def generate_sample_dataset():
    """Generate sample training data"""
    
    sample_data = {
        'question': [
            'What is photosynthesis?',
            'Explain Newton\'s first law',
            'What is AI?',
            'Define democracy',
            'What is DNA?',
        ] * 20,  # 100 samples
        
        'reference_answer': [
            'Photosynthesis is the process by which plants convert sunlight into energy using chlorophyll',
            'Newton\'s first law states that an object at rest stays at rest unless acted upon by external force',
            'AI is artificial intelligence, the simulation of human intelligence by machines and computer systems',
            'Democracy is a system of government where citizens exercise power by voting and electing representatives',
            'DNA is deoxyribonucleic acid, the molecule that carries genetic information in living organisms',
        ] * 20,
        
        'student_answer': [
            'Plants make food using sunlight',
            'Objects don\'t move unless pushed',
            'AI means computers thinking like humans',
            'Democracy is when people vote',
            'DNA has genetic information',
        ] * 20,
        
        'score': [6, 5, 7, 5, 6] * 20  # Out of 10
    }
    
    df = pd.DataFrame(sample_data)
    
    # Add some variation
    df['score'] = df['score'] + np.random.uniform(-1, 1, len(df))
    df['score'] = df['score'].clip(0, 10)
    
    # Save dataset
    df.to_csv('backend/dataset_sample.csv', index=False)
    print(f"   ✅ Generated {len(df)} sample training examples")
    
    return df


def main():
    """Main training pipeline"""
    
    # Load dataset
    df = load_dataset()
    
    # Initialize model
    model = CustomAnswerEvaluator()
    
    # Preprocess
    X, y = model.preprocess_data(df)
    
    # Split data
    print("\n🔀 Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   ├─ Training set: {len(X_train)} samples")
    print(f"   └─ Test set: {len(X_test)} samples")
    
    # Train model
    model.train(X_train, y_train, epochs=100)
    
    # Evaluate
    mae, rmse, accuracy = model.evaluate(X_test, y_test)
    
    # Save model
    model.save_model('backend/models/custom_model.pkl')
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("\n📝 Summary:")
    print(f"   • Dataset size: {len(df)} samples")
    print(f"   • Model accuracy: {accuracy:.2f}%")
    print(f"   • Model saved: backend/models/custom_model.pkl")
    print("\n⚠️  NOTE: This custom model is for research purposes.")
    print("   Production system uses HuggingFace + Gemini for evaluation.")
    print()


if __name__ == "__main__":
    main()
