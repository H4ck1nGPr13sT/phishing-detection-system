#!/usr/bin/env python3
"""
Główny plik aplikacji do wykrywania ataków phishing
"""

import sys
import os
import argparse
from pathlib import Path

# Dodanie ścieżki do modułów
sys.path.append(str(Path(__file__).parent / "src"))

from src.utils.logger import setup_logger
from src.features.data_loader import DataLoader
from src.ml_models.ml_pipeline import MLPipeline
from src.evolutionary.genetic_optimizer import GeneticOptimizer
from src.rule_based.rule_system import RuleBasedSystem
from src.probabilistic.bayesian_system import BayesianSystem
from src.web_app.app import create_app

def main():
    """Główna funkcja aplikacji"""
    parser = argparse.ArgumentParser(description="System wykrywania phishing")
    parser.add_argument("--mode", choices=["train", "predict", "web", "evaluate"], 
                       default="web", help="Tryb działania")
    parser.add_argument("--data", type=str, help="Ścieżka do danych")
    parser.add_argument("--model", type=str, help="Ścieżka do modelu")
    parser.add_argument("--text", type=str, help="Tekst do analizy")
    parser.add_argument("--port", type=int, default=5000, help="Port dla aplikacji webowej")
    
    args = parser.parse_args()
    
    # Konfiguracja loggera
    logger = setup_logger()
    logger.info("Uruchamianie systemu wykrywania phishing")
    
    if args.mode == "train":
        train_models(args.data)
    elif args.mode == "predict":
        predict_phishing(args.text, args.model)
    elif args.mode == "evaluate":
        evaluate_models(args.data)
    elif args.mode == "web":
        run_web_app(args.port)
    else:
        logger.error("Nieznany tryb działania")
        sys.exit(1)

def train_models(data_path):
    """Trenowanie wszystkich modeli"""
    logger = setup_logger()
    logger.info("Rozpoczynanie trenowania modeli")
    
    # Ładowanie danych
    data_loader = DataLoader()
    X_train, X_test, y_train, y_test = data_loader.load_data(data_path)
    
    # Pipeline uczenia maszynowego
    ml_pipeline = MLPipeline()
    ml_models = ml_pipeline.train_all_models(X_train, y_train)
    
    # Optymalizacja algorytmami ewolucyjnymi
    genetic_optimizer = GeneticOptimizer()
    optimized_models = genetic_optimizer.optimize_models(ml_models, X_train, y_train)
    
    # System regułowy
    rule_system = RuleBasedSystem()
    rule_system.train(X_train, y_train)
    
    # System probabilistyczny
    bayesian_system = BayesianSystem()
    bayesian_system.train(X_train, y_train)
    
    # Zapisanie modeli
    save_models(ml_models, optimized_models, rule_system, bayesian_system)
    
    logger.info("Trenowanie zakończone")

def predict_phishing(text, model_path):
    """Predykcja phishing dla podanego tekstu"""
    logger = setup_logger()
    logger.info(f"Analizowanie tekstu: {text[:100]}...")
    
    # Ładowanie modeli
    models = load_models(model_path)
    
    # Ekstrakcja cech
    from src.features.feature_extractor import FeatureExtractor
    feature_extractor = FeatureExtractor()
    features = feature_extractor.extract_features([text])
    
    # Predykcje
    results = {}
    
    # ML models
    for name, model in models['ml_models'].items():
        pred = model.predict(features)[0]
        prob = model.predict_proba(features)[0] if hasattr(model, 'predict_proba') else None
        results[name] = {'prediction': pred, 'probability': prob}
    
    # Rule-based system
    rule_pred = models['rule_system'].predict(features)
    results['rule_based'] = {'prediction': rule_pred[0], 'confidence': rule_pred[1]}
    
    # Bayesian system
    bayes_pred = models['bayesian_system'].predict(features)
    results['bayesian'] = {'prediction': bayes_pred[0], 'probability': bayes_pred[1]}
    
    # Wyświetlenie wyników
    print("\n=== WYNIKI ANALIZY PHISHING ===")
    for method, result in results.items():
        status = "PHISHING" if result['prediction'] == 1 else "BEZPIECZNY"
        print(f"{method.upper()}: {status}")
        if 'probability' in result and result['probability'] is not None:
            print(f"  Prawdopodobieństwo: {result['probability'][1]:.3f}")
        if 'confidence' in result:
            print(f"  Pewność: {result['confidence']:.3f}")
    
    return results

def evaluate_models(data_path):
    """Ewaluacja wszystkich modeli"""
    logger = setup_logger()
    logger.info("Rozpoczynanie ewaluacji modeli")
    
    # Ładowanie danych
    data_loader = DataLoader()
    X_train, X_test, y_train, y_test = data_loader.load_data(data_path)
    
    # Ładowanie modeli
    models = load_models("models/")
    
    # Ewaluacja
    from src.utils.evaluator import ModelEvaluator
    evaluator = ModelEvaluator()
    results = evaluator.evaluate_all_models(models, X_test, y_test)
    
    # Wyświetlenie wyników
    evaluator.print_results(results)
    
    logger.info("Ewaluacja zakończona")

def run_web_app(port=5000):
    """Uruchomienie aplikacji webowej"""
    logger = setup_logger()
    logger.info(f"Uruchamianie aplikacji webowej na porcie {port}")
    
    app = create_app()
    app.run(debug=True, host='0.0.0.0', port=port)

def save_models(ml_models, optimized_models, rule_system, bayesian_system):
    """Zapisanie wszystkich modeli"""
    import joblib
    
    # Tworzenie katalogu models jeśli nie istnieje
    os.makedirs("models", exist_ok=True)
    
    # Zapisanie modeli ML
    for name, model in ml_models.items():
        joblib.dump(model, f"models/{name}_model.pkl")
    
    # Zapisanie zoptymalizowanych modeli
    for name, model in optimized_models.items():
        joblib.dump(model, f"models/{name}_optimized.pkl")
    
    # Zapisanie systemu regułowego
    joblib.dump(rule_system, "models/rule_system.pkl")
    
    # Zapisanie systemu bayesowskiego
    joblib.dump(bayesian_system, "models/bayesian_system.pkl")

def load_models(model_path):
    """Ładowanie wszystkich modeli"""
    import joblib
    
    models = {
        'ml_models': {},
        'rule_system': None,
        'bayesian_system': None
    }
    
    # Ładowanie modeli ML
    ml_model_files = [
        'random_forest_model.pkl',
        'svm_model.pkl', 
        'neural_network_model.pkl',
        'gradient_boosting_model.pkl'
    ]
    
    for model_file in ml_model_files:
        model_path_full = os.path.join(model_path, model_file)
        if os.path.exists(model_path_full):
            name = model_file.replace('_model.pkl', '')
            models['ml_models'][name] = joblib.load(model_path_full)
    
    # Ładowanie systemu regułowego
    rule_path = os.path.join(model_path, "rule_system.pkl")
    if os.path.exists(rule_path):
        models['rule_system'] = joblib.load(rule_path)
    
    # Ładowanie systemu bayesowskiego
    bayes_path = os.path.join(model_path, "bayesian_system.pkl")
    if os.path.exists(bayes_path):
        models['bayesian_system'] = joblib.load(bayes_path)
    
    return models

if __name__ == "__main__":
    main() 
