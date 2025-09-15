"""
Moduł do ewaluacji modeli wykrywania phishing
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List

class ModelEvaluator:
    """Klasa do ewaluacji modeli wykrywania phishing"""
    
    def __init__(self):
        self.metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    
    def evaluate_model(self, model, X_test, y_test, model_name="Model"):
        """
        Ewaluacja pojedynczego modelu
        
        Args:
            model: Model do ewaluacji
            X_test: Dane testowe
            y_test: Etykiety testowe
            model_name: Nazwa modelu
            
        Returns:
            dict: Wyniki ewaluacji
        """
        # Predykcje
        y_pred = model.predict(X_test)
        
        # Prawdopodobieństwa (jeśli dostępne)
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = None
        
        # Obliczenie metryk
        results = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'y_pred': y_pred,
            'y_true': y_test
        }
        
        # AUC jeśli dostępne prawdopodobieństwa
        if y_proba is not None:
            results['auc'] = roc_auc_score(y_test, y_proba)
            results['y_proba'] = y_proba
        
        return results
    
    def evaluate_all_models(self, models, X_test, y_test):
        """
        Ewaluacja wszystkich modeli
        
        Args:
            models: Słownik z modelami
            X_test: Dane testowe
            y_test: Etykiety testowe
            
        Returns:
            dict: Wyniki wszystkich modeli
        """
        results = {}
        
        # Ewaluacja modeli ML
        for name, model in models['ml_models'].items():
            results[name] = self.evaluate_model(model, X_test, y_test, name)
        
        # Ewaluacja systemu regułowego
        if models['rule_system']:
            results['rule_based'] = self.evaluate_model(
                models['rule_system'], X_test, y_test, "Rule-Based"
            )
        
        # Ewaluacja systemu bayesowskiego
        if models['bayesian_system']:
            results['bayesian'] = self.evaluate_model(
                models['bayesian_system'], X_test, y_test, "Bayesian"
            )
        
        return results
    
    def print_results(self, results):
        """
        Wyświetlenie wyników ewaluacji
        
        Args:
            results: Wyniki ewaluacji
        """
        print("\n" + "="*60)
        print("WYNIKI EWALUACJI MODELI")
        print("="*60)
        
        # Tabela z metrykami
        metrics_df = []
        for model_name, result in results.items():
            metrics_df.append({
                'Model': result['model_name'],
                'Accuracy': f"{result['accuracy']:.4f}",
                'Precision': f"{result['precision']:.4f}",
                'Recall': f"{result['recall']:.4f}",
                'F1-Score': f"{result['f1']:.4f}",
                'AUC': f"{result.get('auc', 'N/A')}"
            })
        
        df = pd.DataFrame(metrics_df)
        print(df.to_string(index=False))
        
        # Szczegółowe wyniki dla każdego modelu
        for model_name, result in results.items():
            print(f"\n{'-'*40}")
            print(f"Szczegółowe wyniki: {result['model_name']}")
            print(f"{'-'*40}")
            
            print(f"Accuracy: {result['accuracy']:.4f}")
            print(f"Precision: {result['precision']:.4f}")
            print(f"Recall: {result['recall']:.4f}")
            print(f"F1-Score: {result['f1']:.4f}")
            
            if 'auc' in result:
                print(f"AUC: {result['auc']:.4f}")
            
            # Macierz pomyłek
            print("\nMacierz pomyłek:")
            cm = result['confusion_matrix']
            print(f"True Negatives: {cm[0,0]}")
            print(f"False Positives: {cm[0,1]}")
            print(f"False Negatives: {cm[1,0]}")
            print(f"True Positives: {cm[1,1]}")
    
    def plot_results(self, results, save_path="results/evaluation_results.png"):
        """
        Wykreślenie wyników ewaluacji
        
        Args:
            results: Wyniki ewaluacji
            save_path: Ścieżka do zapisu wykresu
        """
        # Tworzenie katalogu results jeśli nie istnieje
        import os
        os.makedirs('results', exist_ok=True)
        
        # Przygotowanie danych
        model_names = [result['model_name'] for result in results.values()]
        accuracies = [result['accuracy'] for result in results.values()]
        precisions = [result['precision'] for result in results.values()]
        recalls = [result['recall'] for result in results.values()]
        f1_scores = [result['f1'] for result in results.values()]
        
        # Wykres porównawczy
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        ax1.bar(model_names, accuracies, color='skyblue')
        ax1.set_title('Accuracy')
        ax1.set_ylabel('Accuracy')
        ax1.tick_params(axis='x', rotation=45)
        
        # Precision
        ax2.bar(model_names, precisions, color='lightgreen')
        ax2.set_title('Precision')
        ax2.set_ylabel('Precision')
        ax2.tick_params(axis='x', rotation=45)
        
        # Recall
        ax3.bar(model_names, recalls, color='lightcoral')
        ax3.set_title('Recall')
        ax3.set_ylabel('Recall')
        ax3.tick_params(axis='x', rotation=45)
        
        # F1-Score
        ax4.bar(model_names, f1_scores, color='gold')
        ax4.set_title('F1-Score')
        ax4.set_ylabel('F1-Score')
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        # Wykres ROC (jeśli dostępne prawdopodobieństwa)
        models_with_proba = {name: result for name, result in results.items() 
                           if 'y_proba' in result}
        
        if models_with_proba:
            plt.figure(figsize=(10, 8))
            for name, result in models_with_proba.items():
                fpr, tpr, _ = roc_curve(result['y_true'], result['y_proba'])
                auc = result['auc']
                plt.plot(fpr, tpr, label=f"{result['model_name']} (AUC = {auc:.3f})")
            
            plt.plot([0, 1], [0, 1], 'k--', label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curves')
            plt.legend()
            plt.grid(True)
            plt.savefig("results/roc_curves.png", dpi=300, bbox_inches='tight')
            plt.show()
    
    def generate_report(self, results, output_path="results/evaluation_report.txt"):
        """
        Generowanie szczegółowego raportu
        
        Args:
            results: Wyniki ewaluacji
            output_path: Ścieżka do zapisu raportu
        """
        import os
        os.makedirs('results', exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("RAPORT EWALUACJI SYSTEMU WYKRYWANIA PHISHING\n")
            f.write("="*50 + "\n\n")
            
            # Podsumowanie
            f.write("PODSUMOWANIE WYNIKÓW:\n")
            f.write("-"*30 + "\n")
            
            best_model = max(results.items(), key=lambda x: x[1]['f1'])
            f.write(f"Najlepszy model (F1-Score): {best_model[1]['model_name']}\n")
            f.write(f"F1-Score: {best_model[1]['f1']:.4f}\n\n")
            
            # Szczegółowe wyniki
            for model_name, result in results.items():
                f.write(f"MODEL: {result['model_name']}\n")
                f.write("-"*20 + "\n")
                f.write(f"Accuracy: {result['accuracy']:.4f}\n")
                f.write(f"Precision: {result['precision']:.4f}\n")
                f.write(f"Recall: {result['recall']:.4f}\n")
                f.write(f"F1-Score: {result['f1']:.4f}\n")
                
                if 'auc' in result:
                    f.write(f"AUC: {result['auc']:.4f}\n")
                
                f.write("\n")
        
        print(f"Raport zapisany w: {output_path}") 