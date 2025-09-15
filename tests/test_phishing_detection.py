"""
Testy jednostkowe dla systemu wykrywania phishing
"""

import unittest
import numpy as np
import sys
import os

# Dodanie ścieżki do modułów
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from features.feature_extractor import FeatureExtractor
from features.data_loader import DataLoader
from ml_models.ml_pipeline import MLPipeline
from rule_based.rule_system import RuleBasedSystem
from probabilistic.bayesian_system import BayesianSystem

class TestFeatureExtractor(unittest.TestCase):
    """Testy dla ekstraktora cech"""
    
    def setUp(self):
        self.extractor = FeatureExtractor()
    
    def test_extract_features(self):
        """Test ekstrakcji cech"""
        texts = [
            "URGENT: Your account has been suspended! Click here: http://bit.ly/fake-bank",
            "Meeting scheduled for tomorrow at 2 PM in conference room A."
        ]
        
        features = self.extractor.extract_features(texts)
        
        # Sprawdzenie wymiarów
        self.assertEqual(features.shape[0], 2)
        self.assertEqual(features.shape[1], len(self.extractor.get_feature_names()))
        
        # Sprawdzenie czy cechy nie są puste
        self.assertFalse(np.any(np.isnan(features)))
        self.assertFalse(np.any(np.isinf(features)))
    
    def test_phishing_keywords(self):
        """Test wykrywania słów kluczowych phishing"""
        phishing_text = "URGENT: Your password needs to be updated immediately!"
        safe_text = "Meeting scheduled for tomorrow."
        
        phishing_features = self.extractor.extract_features([phishing_text])
        safe_features = self.extractor.extract_features([safe_text])
        
        # Sprawdzenie czy phishing ma więcej słów kluczowych
        phishing_keyword_count = phishing_features[0][1]  # Indeks słów kluczowych
        safe_keyword_count = safe_features[0][1]
        
        self.assertGreater(phishing_keyword_count, safe_keyword_count)
    
    def test_url_features(self):
        """Test wykrywania URL-i"""
        text_with_url = "Click here: http://bit.ly/fake-bank"
        text_without_url = "Meeting scheduled for tomorrow."
        
        features_with_url = self.extractor.extract_features([text_with_url])
        features_without_url = self.extractor.extract_features([text_without_url])
        
        # Sprawdzenie czy tekst z URL ma większą liczbę URL-i
        url_count_with = features_with_url[0][6]  # Indeks liczby URL-i
        url_count_without = features_without_url[0][6]
        
        self.assertGreater(url_count_with, url_count_without)

class TestDataLoader(unittest.TestCase):
    """Testy dla ładowania danych"""
    
    def setUp(self):
        self.data_loader = DataLoader()
    
    def test_generate_synthetic_data(self):
        """Test generowania syntetycznych danych"""
        X_train, X_test, y_train, y_test = self.data_loader._generate_synthetic_data()
        
        # Sprawdzenie wymiarów
        self.assertGreater(X_train.shape[0], 0)
        self.assertGreater(X_test.shape[0], 0)
        self.assertEqual(X_train.shape[1], X_test.shape[1])
        self.assertEqual(len(y_train), X_train.shape[0])
        self.assertEqual(len(y_test), X_test.shape[0])
        
        # Sprawdzenie czy są dwie klasy
        unique_classes = np.unique(np.concatenate([y_train, y_test]))
        self.assertEqual(len(unique_classes), 2)
        self.assertTrue(all(cls in [0, 1] for cls in unique_classes))

class TestMLPipeline(unittest.TestCase):
    """Testy dla pipeline uczenia maszynowego"""
    
    def setUp(self):
        self.pipeline = MLPipeline()
        
        # Generowanie małego zbioru testowego
        self.X_train = np.random.rand(50, 20)
        self.y_train = np.random.randint(0, 2, 50)
    
    def test_train_random_forest(self):
        """Test trenowania Random Forest"""
        model = self.pipeline._train_random_forest(self.X_train, self.y_train)
        
        # Sprawdzenie czy model został wytrenowany
        self.assertIsNotNone(model)
        self.assertTrue(hasattr(model, 'predict'))
        
        # Test predykcji
        X_test = np.random.rand(10, 20)
        predictions = model.predict(X_test)
        self.assertEqual(len(predictions), 10)
    
    def test_train_svm(self):
        """Test trenowania SVM"""
        model = self.pipeline._train_svm(self.X_train, self.y_train)
        
        # Sprawdzenie czy model został wytrenowany
        self.assertIsNotNone(model)
        self.assertTrue(hasattr(model, 'predict'))
        
        # Test predykcji
        X_test = np.random.rand(10, 20)
        predictions = model.predict(X_test)
        self.assertEqual(len(predictions), 10)

class TestRuleBasedSystem(unittest.TestCase):
    """Testy dla systemu regułowego"""
    
    def setUp(self):
        self.rule_system = RuleBasedSystem()
        
        # Generowanie małego zbioru testowego
        self.X_train = np.random.rand(50, 20)
        self.y_train = np.random.randint(0, 2, 50)
    
    def test_initialize_rules(self):
        """Test inicjalizacji reguł"""
        self.assertGreater(len(self.rule_system.rules), 0)
        
        # Sprawdzenie czy każda reguła ma wymagane atrybuty
        for rule in self.rule_system.rules:
            self.assertIn('name', rule)
            self.assertIn('description', rule)
            self.assertIn('function', rule)
            self.assertIn('weight', rule)
    
    def test_phishing_keywords_rule(self):
        """Test reguły słów kluczowych phishing"""
        phishing_text = "URGENT: Your password needs to be updated!"
        safe_text = "Meeting scheduled for tomorrow."
        
        phishing_score = self.rule_system._check_phishing_keywords(phishing_text)
        safe_score = self.rule_system._check_phishing_keywords(safe_text)
        
        # Sprawdzenie czy phishing ma wyższy wynik
        self.assertGreater(phishing_score, safe_score)
    
    def test_suspicious_urls_rule(self):
        """Test reguły podejrzanych URL-i"""
        text_with_suspicious_url = "Click here: http://bit.ly/fake-bank"
        text_with_normal_url = "Visit our website: https://example.com"
        
        suspicious_score = self.rule_system._check_suspicious_urls(text_with_suspicious_url)
        normal_score = self.rule_system._check_suspicious_urls(text_with_normal_url)
        
        # Sprawdzenie czy podejrzany URL ma wyższy wynik
        self.assertGreater(suspicious_score, normal_score)
    
    def test_calculate_score(self):
        """Test obliczania wyniku"""
        text = "URGENT: Your account suspended! Click: http://bit.ly/fake-bank"
        score = self.rule_system._calculate_score(text)
        
        # Sprawdzenie czy wynik jest w zakresie [0, 1]
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 1)

class TestBayesianSystem(unittest.TestCase):
    """Testy dla systemu bayesowskiego"""
    
    def setUp(self):
        self.bayesian_system = BayesianSystem()
        
        # Generowanie małego zbioru testowego
        self.X_train = np.random.rand(50, 20)
        self.y_train = np.random.randint(0, 2, 50)
    
    def test_train_custom_bayesian(self):
        """Test trenowania własnego modelu bayesowskiego"""
        self.bayesian_system._train_custom_bayesian(self.X_train, self.y_train)
        
        # Sprawdzenie czy parametry zostały obliczone
        self.assertIsNotNone(self.bayesian_system.class_priors)
        self.assertIsNotNone(self.bayesian_system.likelihoods)
        
        # Sprawdzenie czy prawdopodobieństwa a priori sumują się do 1
        total_prior = sum(self.bayesian_system.class_priors.values())
        self.assertAlmostEqual(total_prior, 1.0, places=5)
    
    def test_gaussian_probability(self):
        """Test obliczania prawdopodobieństwa z rozkładu normalnego"""
        x = 1.0
        mean = 0.0
        std = 1.0
        
        prob = self.bayesian_system._gaussian_probability(x, mean, std)
        
        # Sprawdzenie czy prawdopodobieństwo jest dodatnie
        self.assertGreater(prob, 0)
        
        # Sprawdzenie czy prawdopodobieństwo jest mniejsze od 1
        self.assertLess(prob, 1)
    
    def test_custom_bayesian_predict(self):
        """Test predykcji z własnego modelu bayesowskiego"""
        # Trenowanie modelu
        self.bayesian_system._train_custom_bayesian(self.X_train, self.y_train)
        
        # Test predykcji
        features = np.random.rand(20)
        prediction, probability = self.bayesian_system._custom_bayesian_predict(features)
        
        # Sprawdzenie czy predykcja jest binarna
        self.assertIn(prediction, [0, 1])
        
        # Sprawdzenie czy prawdopodobieństwo jest w zakresie [0, 1]
        self.assertGreaterEqual(probability, 0)
        self.assertLessEqual(probability, 1)

class TestIntegration(unittest.TestCase):
    """Testy integracyjne"""
    
    def test_full_pipeline(self):
        """Test pełnego pipeline"""
        # Generowanie danych
        data_loader = DataLoader()
        X_train, X_test, y_train, y_test = data_loader._generate_synthetic_data()
        
        # Ekstrakcja cech
        feature_extractor = FeatureExtractor()
        features_train = feature_extractor.extract_features(["Test text"] * len(X_train))
        features_test = feature_extractor.extract_features(["Test text"] * len(X_test))
        
        # Trenowanie systemu regułowego
        rule_system = RuleBasedSystem()
        rule_system.train(features_train, y_train)
        
        # Predykcja
        predictions, confidences = rule_system.predict(features_test)
        
        # Sprawdzenie wyników
        self.assertEqual(len(predictions), len(y_test))
        self.assertEqual(len(confidences), len(y_test))
        self.assertTrue(all(pred in [0, 1] for pred in predictions))
        self.assertTrue(all(conf >= 0 for conf in confidences))

def run_tests():
    """Uruchomienie wszystkich testów"""
    # Tworzenie test suite
    test_suite = unittest.TestSuite()
    
    # Dodanie testów
    test_classes = [
        TestFeatureExtractor,
        TestDataLoader,
        TestMLPipeline,
        TestRuleBasedSystem,
        TestBayesianSystem,
        TestIntegration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # Uruchomienie testów
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    return result.wasSuccessful()

if __name__ == "__main__":
    print("🧪 Uruchamianie testów jednostkowych...")
    success = run_tests()
    
    if success:
        print("\n✅ Wszystkie testy przeszły pomyślnie!")
    else:
        print("\n❌ Niektóre testy nie przeszły!")
    
    print("\n📊 Podsumowanie:")
    print("   - Testy ekstrakcji cech")
    print("   - Testy ładowania danych")
    print("   - Testy pipeline ML")
    print("   - Testy systemu regułowego")
    print("   - Testy systemu bayesowskiego")
    print("   - Testy integracyjne") 