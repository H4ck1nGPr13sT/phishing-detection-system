#!/usr/bin/env python3
"""
Skrypt demonstracyjny do szybkiego uruchomienia systemu wykrywania phishing
"""

import sys
import os
import argparse
from pathlib import Path

# Dodanie ścieżki do modułów
sys.path.append(str(Path(__file__).parent / "src"))

def main():
    """Główna funkcja demonstracji"""
    parser = argparse.ArgumentParser(description="Demonstracja systemu wykrywania phishing")
    parser.add_argument("--mode", choices=["quick", "full", "web", "test"], 
                       default="quick", help="Tryb demonstracji")
    parser.add_argument("--text", type=str, 
                       default="URGENT: Your account has been suspended! Click here: http://bit.ly/fake-bank",
                       help="Tekst do analizy")
    
    args = parser.parse_args()
    
    print("🛡️ System Wykrywania Ataków Phishing")
    print("=" * 50)
    
    if args.mode == "quick":
        quick_demo(args.text)
    elif args.mode == "full":
        full_demo()
    elif args.mode == "web":
        web_demo()
    elif args.mode == "test":
        test_demo()
    else:
        print("❌ Nieznany tryb demonstracji")
        sys.exit(1)

def quick_demo(text: str):
    """Szybka demonstracja"""
    print("🚀 Szybka demonstracja systemu...")
    
    try:
        # Import modułów
        from features.feature_extractor import FeatureExtractor
        from rule_based.rule_system import RuleBasedSystem
        
        print(f"\n📝 Analizowany tekst: {text}")
        
        # Ekstrakcja cech
        print("\n🔍 Ekstrakcja cech...")
        feature_extractor = FeatureExtractor()
        features = feature_extractor.extract_features([text])
        
        # Analiza regułowa
        print("📋 Analiza regułowa...")
        rule_system = RuleBasedSystem()
        rule_system.print_rule_explanations(text)
        
        # Predykcja
        predictions, confidences = rule_system.predict(features)
        prediction = predictions[0]
        confidence = confidences[0]
        
        print(f"\n🎯 WYNIK KOŃCOWY:")
        status = "🔴 PHISHING" if prediction == 1 else "🟢 BEZPIECZNY"
        print(f"   Status: {status}")
        print(f"   Pewność: {confidence:.1%}")
        
        print("\n✅ Demonstracja zakończona pomyślnie!")
        
    except Exception as e:
        print(f"❌ Błąd podczas demonstracji: {e}")
        print("💡 Spróbuj uruchomić 'pip install -r requirements.txt'")

def full_demo():
    """Pełna demonstracja z trenowaniem modeli"""
    print("🚀 Pełna demonstracja z trenowaniem modeli...")
    
    try:
        # Import modułów
        from features.data_loader import DataLoader
        from ml_models.ml_pipeline import MLPipeline
        from evolutionary.genetic_optimizer import GeneticOptimizer
        from rule_based.rule_system import RuleBasedSystem
        from probabilistic.bayesian_system import BayesianSystem
        from utils.evaluator import ModelEvaluator
        
        # 1. Ładowanie danych
        print("\n📊 1. Ładowanie danych...")
        data_loader = DataLoader()
        X_train, X_test, y_train, y_test = data_loader.load_data()
        
        # 2. Trenowanie modeli ML
        print("\n🤖 2. Trenowanie modeli uczenia maszynowego...")
        ml_pipeline = MLPipeline()
        ml_models = ml_pipeline.train_all_models(X_train, y_train)
        
        # 3. Optymalizacja genetyczna
        print("\n🧬 3. Optymalizacja algorytmami ewolucyjnymi...")
        genetic_optimizer = GeneticOptimizer(population_size=20, generations=10)
        optimized_models = genetic_optimizer.optimize_models(ml_models, X_train, y_train)
        
        # 4. System regułowy
        print("\n📋 4. Trenowanie systemu regułowego...")
        rule_system = RuleBasedSystem()
        rule_system.train(X_train, y_train)
        
        # 5. System bayesowski
        print("\n📊 5. Trenowanie systemu bayesowskiego...")
        bayesian_system = BayesianSystem()
        bayesian_system.train(X_train, y_train)
        
        # 6. Ewaluacja
        print("\n📈 6. Ewaluacja wszystkich modeli...")
        evaluator = ModelEvaluator()
        all_models = {
            'ml_models': ml_models,
            'rule_system': rule_system,
            'bayesian_system': bayesian_system
        }
        results = evaluator.evaluate_all_models(all_models, X_test, y_test)
        
        # Wyświetlenie wyników
        evaluator.print_results(results)
        
        print("\n✅ Pełna demonstracja zakończona pomyślnie!")
        
    except Exception as e:
        print(f"❌ Błąd podczas pełnej demonstracji: {e}")
        print("💡 Sprawdź czy wszystkie zależności są zainstalowane")

def web_demo():
    """Demonstracja aplikacji webowej"""
    print("🌐 Uruchamianie aplikacji webowej...")
    
    try:
        from src.web_app.app import create_app
        
        app = create_app()
        print("✅ Aplikacja webowa uruchomiona!")
        print("🌐 Otwórz przeglądarkę i przejdź do: http://localhost:5000")
        print("⏹️  Naciśnij Ctrl+C aby zatrzymać")
        
        app.run_server(debug=True, host='0.0.0.0', port=5000)
        
    except Exception as e:
        print(f"❌ Błąd podczas uruchamiania aplikacji webowej: {e}")
        print("💡 Sprawdź czy wszystkie zależności są zainstalowane")

def test_demo():
    """Demonstracja testów"""
    print("🧪 Uruchamianie testów jednostkowych...")
    
    try:
        from tests.test_phishing_detection import run_tests
        
        success = run_tests()
        
        if success:
            print("\n✅ Wszystkie testy przeszły pomyślnie!")
        else:
            print("\n❌ Niektóre testy nie przeszły!")
            
    except Exception as e:
        print(f"❌ Błąd podczas uruchamiania testów: {e}")

def install_dependencies():
    """Instalacja zależności"""
    print("📦 Instalacja zależności...")
    
    try:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Zależności zainstalowane pomyślnie!")
        return True
    except Exception as e:
        print(f"❌ Błąd podczas instalacji zależności: {e}")
        return False

if __name__ == "__main__":
    # Sprawdzenie czy zależności są zainstalowane
    try:
        import numpy
        import sklearn
        import nltk
        import textblob
    except ImportError:
        print("⚠️  Brakujące zależności!")
        response = input("Czy chcesz zainstalować zależności? (y/n): ")
        if response.lower() == 'y':
            if install_dependencies():
                print("🔄 Uruchamianie demonstracji...")
            else:
                print("❌ Nie można zainstalować zależności. Zakończono.")
                sys.exit(1)
        else:
            print("❌ Zależności wymagane do uruchomienia systemu.")
            sys.exit(1)
    
    main() 