"""
Model Evaluation Script
Evaluates all models and generates accuracy metrics and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    hamming_loss, jaccard_score, f1_score, precision_score, recall_score
)
from sklearn.model_selection import train_test_split
from enhanced_emotion_classifier import EnhancedEmotionClassifier
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def evaluate_multilabel_model(classifier, X_test, y_test, emotion_labels):
    """Evaluate multi-label emotion classifier"""
    print("\n" + "=" * 70)
    print("Multi-label Emotion Classifier Evaluation")
    print("=" * 70)
    
    predictions = classifier.models['multilabel'].predict(X_test, verbose=0)
    
    # Convert to binary predictions (threshold = 0.5)
    predictions_binary = (predictions >= 0.5).astype(int)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions_binary)
    hamming = hamming_loss(y_test, predictions_binary)
    jaccard = jaccard_score(y_test, predictions_binary, average='macro')
    f1_macro = f1_score(y_test, predictions_binary, average='macro')
    f1_micro = f1_score(y_test, predictions_binary, average='micro')
    
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Hamming Loss: {hamming:.4f} (lower is better)")
    print(f"Jaccard Score (macro): {jaccard:.4f}")
    print(f"F1 Score (macro): {f1_macro:.4f}")
    print(f"F1 Score (micro): {f1_micro:.4f}")
    
    # Per-emotion metrics
    print("\nPer-Emotion Metrics:")
    for i, emotion in enumerate(emotion_labels):
        precision = precision_score(y_test[:, i], predictions_binary[:, i], zero_division=0)
        recall = recall_score(y_test[:, i], predictions_binary[:, i], zero_division=0)
        f1 = f1_score(y_test[:, i], predictions_binary[:, i], zero_division=0)
        print(f"  {emotion:10s} - Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")
    
    return {
        'accuracy': accuracy,
        'hamming_loss': hamming,
        'jaccard_score': jaccard,
        'f1_macro': f1_macro,
        'f1_micro': f1_micro,
        'predictions': predictions_binary
    }

def evaluate_sarcasm_model(classifier, X_test, y_test):
    """Evaluate sarcasm detection model"""
    print("\n" + "=" * 70)
    print("Sarcasm Detection Model Evaluation")
    print("=" * 70)
    
    predictions = classifier.models['sarcasm'].predict(X_test, verbose=0)
    predictions_binary = (predictions >= 0.5).astype(int).flatten()
    
    accuracy = accuracy_score(y_test, predictions_binary)
    precision = precision_score(y_test, predictions_binary, zero_division=0)
    recall = recall_score(y_test, predictions_binary, zero_division=0)
    f1 = f1_score(y_test, predictions_binary, zero_division=0)
    
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, predictions_binary)
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives:  {cm[0][0]}")
    print(f"  False Positives: {cm[0][1]}")
    print(f"  False Negatives: {cm[1][0]}")
    print(f"  True Positives:  {cm[1][1]}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm
    }

def evaluate_intensity_model(classifier, X_test, y_test):
    """Evaluate emotion intensity model"""
    print("\n" + "=" * 70)
    print("Emotion Intensity Model Evaluation")
    print("=" * 70)
    
    predictions = classifier.models['intensity'].predict(X_test, verbose=0)
    
    # Calculate Mean Absolute Error (MAE) and Mean Squared Error (MSE)
    mae = np.mean(np.abs(predictions - y_test))
    mse = np.mean((predictions - y_test) ** 2)
    rmse = np.sqrt(mse)
    
    print(f"\nMean Absolute Error (MAE): {mae:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
    
    # Per-emotion MAE
    print("\nPer-Emotion MAE:")
    for i, emotion in enumerate(classifier.emotions):
        emotion_mae = np.mean(np.abs(predictions[:, i] - y_test[:, i]))
        print(f"  {emotion:10s} - MAE: {emotion_mae:.4f}")
    
    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse
    }

def evaluate_context_model(classifier, X_context_test, X_target_test, y_test, emotion_labels):
    """Evaluate context-aware model"""
    print("\n" + "=" * 70)
    print("Context-Aware Model Evaluation")
    print("=" * 70)
    
    predictions = classifier.models['context'].predict([X_context_test, X_target_test], verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    true_labels = np.argmax(y_test, axis=1)
    
    accuracy = accuracy_score(true_labels, predicted_labels)
    
    print(f"\nAccuracy: {accuracy:.4f}")
    
    # Per-emotion metrics
    print("\nPer-Emotion Metrics:")
    for i, emotion in enumerate(emotion_labels):
        emotion_true = (true_labels == i)
        emotion_pred = (predicted_labels == i)
        if np.sum(emotion_true) > 0:
            precision = precision_score(emotion_true, emotion_pred, zero_division=0)
            recall = recall_score(emotion_true, emotion_pred, zero_division=0)
            f1 = f1_score(emotion_true, emotion_pred, zero_division=0)
            print(f"  {emotion:10s} - Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")
    
    # Confusion matrix
    cm = confusion_matrix(true_labels, predicted_labels)
    
    return {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'predictions': predicted_labels
    }

def create_visualizations(results, emotion_labels, output_dir='evaluation_results'):
    """Create visualization plots"""
    Path(output_dir).mkdir(exist_ok=True)
    
    # 1. Model Accuracy Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    models = ['Multi-label', 'Sarcasm', 'Context-Aware']
    accuracies = [
        results['multilabel']['accuracy'],
        results['sarcasm']['accuracy'],
        results['context']['accuracy']
    ]
    
    bars = ax.bar(models, accuracies, color=['#667eea', '#f093fb', '#4facfe'])
    ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.3f}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/model_accuracy_comparison.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved: {output_dir}/model_accuracy_comparison.png")
    plt.close()
    
    # 2. Multi-label Per-Emotion F1 Scores
    fig, ax = plt.subplots(figsize=(12, 6))
    f1_scores = []
    for emotion in emotion_labels:
        idx = emotion_labels.index(emotion)
        f1 = f1_score(results['multilabel']['y_test'][:, idx], 
                     results['multilabel']['predictions'][:, idx], zero_division=0)
        f1_scores.append(f1)
    
    bars = ax.bar(emotion_labels, f1_scores, color=sns.color_palette("husl", len(emotion_labels)))
    ax.set_ylabel('F1 Score', fontsize=12, fontweight='bold')
    ax.set_title('Multi-label Model: Per-Emotion F1 Scores', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    plt.xticks(rotation=45)
    
    for bar, score in zip(bars, f1_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.3f}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/multilabel_per_emotion_f1.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/multilabel_per_emotion_f1.png")
    plt.close()
    
    # 3. Sarcasm Confusion Matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = results['sarcasm']['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Not Sarcastic', 'Sarcastic'],
                yticklabels=['Not Sarcastic', 'Sarcastic'])
    ax.set_title('Sarcasm Detection: Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/sarcasm_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/sarcasm_confusion_matrix.png")
    plt.close()
    
    # 4. Context-Aware Confusion Matrix
    fig, ax = plt.subplots(figsize=(10, 8))
    cm = results['context']['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='viridis', ax=ax,
                xticklabels=emotion_labels, yticklabels=emotion_labels)
    ax.set_title('Context-Aware Model: Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/context_confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/context_confusion_matrix.png")
    plt.close()
    
    # 5. Intensity Model MAE per Emotion
    fig, ax = plt.subplots(figsize=(12, 6))
    mae_scores = []
    for emotion in emotion_labels:
        idx = emotion_labels.index(emotion)
        mae = np.mean(np.abs(results['intensity']['predictions'][:, idx] - 
                           results['intensity']['y_test'][:, idx]))
        mae_scores.append(mae)
    
    bars = ax.bar(emotion_labels, mae_scores, color=sns.color_palette("coolwarm", len(emotion_labels)))
    ax.set_ylabel('Mean Absolute Error', fontsize=12, fontweight='bold')
    ax.set_title('Intensity Model: MAE per Emotion (Lower is Better)', fontsize=14, fontweight='bold')
    plt.xticks(rotation=45)
    
    for bar, mae in zip(bars, mae_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mae:.3f}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/intensity_mae_per_emotion.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/intensity_mae_per_emotion.png")
    plt.close()
    
    # 6. Overall Metrics Summary
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Multi-label metrics
    ml_metrics = ['Accuracy', 'Jaccard', 'F1-Macro', 'F1-Micro']
    ml_values = [
        results['multilabel']['accuracy'],
        results['multilabel']['jaccard_score'],
        results['multilabel']['f1_macro'],
        results['multilabel']['f1_micro']
    ]
    axes[0, 0].bar(ml_metrics, ml_values, color='#667eea')
    axes[0, 0].set_title('Multi-label Model Metrics', fontweight='bold')
    axes[0, 0].set_ylim([0, 1])
    for i, v in enumerate(ml_values):
        axes[0, 0].text(i, v, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Sarcasm metrics
    sar_metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
    sar_values = [
        results['sarcasm']['accuracy'],
        results['sarcasm']['precision'],
        results['sarcasm']['recall'],
        results['sarcasm']['f1']
    ]
    axes[0, 1].bar(sar_metrics, sar_values, color='#f093fb')
    axes[0, 1].set_title('Sarcasm Detection Metrics', fontweight='bold')
    axes[0, 1].set_ylim([0, 1])
    for i, v in enumerate(sar_values):
        axes[0, 1].text(i, v, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Intensity metrics
    int_metrics = ['MAE', 'MSE', 'RMSE']
    int_values = [
        results['intensity']['mae'],
        results['intensity']['mse'],
        results['intensity']['rmse']
    ]
    # Normalize for visualization (divide by max)
    int_max = max(int_values)
    int_normalized = [v / int_max for v in int_values]
    axes[1, 0].bar(int_metrics, int_normalized, color='#4facfe')
    axes[1, 0].set_title('Intensity Model Metrics (Normalized)', fontweight='bold')
    axes[1, 0].set_ylim([0, 1])
    for i, (v, nv) in enumerate(zip(int_values, int_normalized)):
        axes[1, 0].text(i, nv, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Context accuracy
    axes[1, 1].bar(['Accuracy'], [results['context']['accuracy']], color='#43e97b')
    axes[1, 1].set_title('Context-Aware Model Accuracy', fontweight='bold')
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].text(0, results['context']['accuracy'], 
                    f'{results["context"]["accuracy"]:.3f}', 
                    ha='center', va='bottom', fontweight='bold', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/overall_metrics_summary.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/overall_metrics_summary.png")
    plt.close()
    
    print(f"\n✅ All visualizations saved to {output_dir}/")

def main():
    """Main evaluation function"""
    print("=" * 70)
    print("Enhanced Emotion Classification - Model Evaluation")
    print("=" * 70)
    
    # Load classifier
    classifier = EnhancedEmotionClassifier()
    classifier.load_models('models')
    
    # Load data
    from train_enhanced_model import load_and_prepare_data
    data = load_and_prepare_data()
    
    results = {}
    
    # 1. Evaluate Multi-label Model
    print("\n" + "=" * 70)
    print("Evaluating Multi-label Model...")
    print("=" * 70)
    
    multilabel_data = data['multilabel']
    import ast
    if 'emotion_list' in multilabel_data.columns:
        multilabel_data['emotion_list'] = multilabel_data['emotion_list'].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith('[') else x
        )
    else:
        multilabel_data['emotion_list'] = multilabel_data['emotions'].apply(lambda x: x.split(','))
    
    X_ml, y_ml = classifier.prepare_multilabel_data(
        multilabel_data['text'].tolist(),
        multilabel_data['emotion_list'].tolist()
    )
    
    X_ml_train, X_ml_test, y_ml_train, y_ml_test = train_test_split(
        X_ml, y_ml, test_size=0.2, random_state=42
    )
    
    ml_results = evaluate_multilabel_model(classifier, X_ml_test, y_ml_test, classifier.emotions)
    ml_results['y_test'] = y_ml_test
    results['multilabel'] = ml_results
    
    # 2. Evaluate Sarcasm Model
    print("\n" + "=" * 70)
    print("Evaluating Sarcasm Model...")
    print("=" * 70)
    
    sarcasm_data = data['sarcasm']
    X_sar, y_sar = classifier.prepare_sarcasm_data(
        sarcasm_data['text'].tolist(),
        sarcasm_data['sarcastic'].tolist()
    )
    
    X_sar_train, X_sar_test, y_sar_train, y_sar_test = train_test_split(
        X_sar, y_sar, test_size=0.2, random_state=42
    )
    
    sar_results = evaluate_sarcasm_model(classifier, X_sar_test, y_sar_test)
    results['sarcasm'] = sar_results
    
    # 3. Evaluate Intensity Model
    print("\n" + "=" * 70)
    print("Evaluating Intensity Model...")
    print("=" * 70)
    
    intensity_data = data['intensity']
    X_int, y_int = classifier.prepare_intensity_data(
        intensity_data['text'].tolist(),
        intensity_data['emotion'].tolist(),
        intensity_data['intensity'].tolist()
    )
    
    X_int_train, X_int_test, y_int_train, y_int_test = train_test_split(
        X_int, y_int, test_size=0.2, random_state=42
    )
    
    int_results = evaluate_intensity_model(classifier, X_int_test, y_int_test)
    int_results['predictions'] = classifier.models['intensity'].predict(X_int_test, verbose=0)
    int_results['y_test'] = y_int_test
    results['intensity'] = int_results
    
    # 4. Evaluate Context Model
    print("\n" + "=" * 70)
    print("Evaluating Context Model...")
    print("=" * 70)
    
    context_data = data['context'].head(10000)
    import ast
    context_lists = []
    for ctx in context_data['context'].tolist():
        if isinstance(ctx, str):
            try:
                parsed = ast.literal_eval(ctx)
                context_lists.append(parsed if isinstance(parsed, list) else [parsed])
            except:
                context_lists.append([ctx])
        elif isinstance(ctx, list):
            context_lists.append(ctx)
        else:
            context_lists.append([str(ctx)])
    
    X_ctx, y_ctx, le = classifier.prepare_context_data(
        context_lists,
        context_data['target_text'].tolist(),
        context_data['target_emotion'].tolist()
    )
    
    X_context, X_target = X_ctx[0], X_ctx[1]
    X_context_train, X_context_test, X_target_train, X_target_test, y_ctx_train, y_ctx_test = train_test_split(
        X_context, X_target, y_ctx, test_size=0.2, random_state=42
    )
    
    ctx_results = evaluate_context_model(
        classifier, X_context_test, X_target_test, y_ctx_test, classifier.emotions
    )
    results['context'] = ctx_results
    
    # Create visualizations
    print("\n" + "=" * 70)
    print("Creating Visualizations...")
    print("=" * 70)
    create_visualizations(results, classifier.emotions)
    
    # Summary
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    print(f"Multi-label Accuracy: {results['multilabel']['accuracy']:.4f}")
    print(f"Sarcasm Accuracy: {results['sarcasm']['accuracy']:.4f}")
    print(f"Context-Aware Accuracy: {results['context']['accuracy']:.4f}")
    print(f"Intensity MAE: {results['intensity']['mae']:.4f}")
    print("\n✅ Evaluation complete! Check 'evaluation_results/' folder for visualizations.")

if __name__ == "__main__":
    main()

