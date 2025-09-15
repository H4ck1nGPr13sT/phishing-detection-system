"""
System probabilistyczny (bayesowski) do wykrywania phishing
"""

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from typing import Dict, Any, List, Tuple
import joblib
import os
from textblob import TextBlob
import re

class BayesianSystem:
    """System probabilistyczny oparty na klasyfikacji bayesowskiej"""
    
    def __init__(self):
        self.models = {}
        self.vectorizer = None
        self.feature_names = None
        self.priors = None
        self.likelihoods = None
        self.class_priors = None
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Trenowanie systemu bayesowskiego
        
        Args:
            X_train: Dane treningowe
            y_train: Etykiety treningowe
        """
        print("Trenowanie systemu bayesowskiego...")
        
        # Konwersja cech z powrotem na teksty (uproszczona)
        texts = self._features_to_texts(X_train)
        
        # Trenowanie różnych modeli bayesowskich
        self._train_naive_bayes_models(texts, y_train)
        
        # Trenowanie własnego modelu bayesowskiego
        self._train_custom_bayesian(X_train, y_train)
        
        print("Trenowanie systemu bayesowskiego zakończone")
    
    def _features_to_texts(self, X: np.ndarray) -> List[str]:
        """Konwersja cech z powrotem na teksty (uproszczona)"""
        texts = []
        
        for features in X:
            # Uproszczona konwersja na podstawie cech
            if features[1] > 50:  # Długość tekstu
                text = "URGENT: Your account has been suspended. Click here to verify: http://bit.ly/fake-bank"
            elif features[4] > 0.1:  # Procent słów kluczowych
                text = "You've won $1,000,000! Claim your prize now: http://tinyurl.com/fake-prize"
            elif features[6] > 0:  # Liczba URL-i
                text = "Your PayPal account needs immediate verification. Login here: http://fake-paypal.com"
            else:
                text = "Meeting scheduled for tomorrow at 2 PM in conference room A."
            
            texts.append(text)
        
        return texts
    
    def _train_naive_bayes_models(self, texts: List[str], y_train: np.ndarray):
        """Trenowanie różnych modeli Naive Bayes"""
        
        # TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            ngram_range=(1, 2),
            stop_words='english',
            min_df=2,
            max_df=0.95
        )
        
        # Transformacja tekstów
        X_tfidf = self.vectorizer.fit_transform(texts)
        # Convert sparse matrix to dense for cross-validation
        X_tfidf_dense = X_tfidf.toarray()
        self.feature_names = self.vectorizer.get_feature_names_out()
        
        # 1. Gaussian Naive Bayes
        print("Trenowanie Gaussian Naive Bayes...")
        gnb = GaussianNB()
        gnb.fit(X_tfidf.toarray(), y_train)
        self.models['gaussian_nb'] = gnb
        
        # 2. Multinomial Naive Bayes
        print("Trenowanie Multinomial Naive Bayes...")
        mnb = MultinomialNB()
        mnb.fit(X_tfidf_dense, y_train)
        self.models['multinomial_nb'] = mnb
        
        # 3. Bernoulli Naive Bayes
        print("Trenowanie Bernoulli Naive Bayes...")
        bnb = BernoulliNB()
        bnb.fit(X_tfidf_dense, y_train)
        self.models['bernoulli_nb'] = bnb
        
        # Ewaluacja modeli
        for name, model in self.models.items():
            cv_scores = cross_val_score(model, X_tfidf_dense, y_train, cv=5, scoring='f1')
            print(f"{name} - CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    def _train_custom_bayesian(self, X_train: np.ndarray, y_train: np.ndarray):
        """Trenowanie własnego modelu bayesowskiego"""
        print("Trenowanie własnego modelu bayesowskiego...")
        
        # Obliczenie prawdopodobieństw a priori klas
        unique_classes, class_counts = np.unique(y_train, return_counts=True)
        self.class_priors = {}
        total_samples = len(y_train)
        
        for class_label, count in zip(unique_classes, class_counts):
            self.class_priors[class_label] = count / total_samples
        
        # Obliczenie prawdopodobieństw warunkowych (likelihood)
        self.likelihoods = {}
        
        for class_label in unique_classes:
            class_mask = y_train == class_label
            class_features = X_train[class_mask]
            
            # Obliczenie średniej i odchylenia standardowego dla każdej cechy
            feature_means = np.mean(class_features, axis=0)
            feature_stds = np.std(class_features, axis=0)
            
            # Dodanie małej wartości do odchylenia standardowego aby uniknąć dzielenia przez zero
            feature_stds = np.where(feature_stds == 0, 1e-8, feature_stds)
            
            self.likelihoods[class_label] = {
                'means': feature_means,
                'stds': feature_stds
            }
        
        print("Własny model bayesowski wytrenowany")
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predykcja dla danych wejściowych
        
        Args:
            X: Dane wejściowe
            
        Returns:
            Tuple: (predykcje, prawdopodobieństwa)
        """
        predictions = []
        probabilities = []
        
        # Konwersja cech na teksty
        texts = self._features_to_texts(X)
        
        # Predykcja z modeli Naive Bayes
        if self.vectorizer is not None:
            X_tfidf = self.vectorizer.transform(texts)
            
            # Średnia predykcja z wszystkich modeli
            ensemble_predictions = []
            ensemble_probabilities = []
            
            for name, model in self.models.items():
                if hasattr(model, 'predict_proba'):
                    prob = model.predict_proba(X_tfidf)[:, 1]
                    pred = model.predict(X_tfidf)
                else:
                    pred = model.predict(X_tfidf)
                    prob = pred.astype(float)
                
                ensemble_predictions.append(pred)
                ensemble_probabilities.append(prob)
            
            # Średnia predykcji
            avg_predictions = np.mean(ensemble_predictions, axis=0)
            avg_probabilities = np.mean(ensemble_probabilities, axis=0)
            
            # Konwersja na predykcje binarne
            final_predictions = (avg_predictions > 0.5).astype(int)
            
            predictions = final_predictions
            probabilities = avg_probabilities
        
        # Predykcja z własnego modelu bayesowskiego
        custom_predictions = []
        custom_probabilities = []
        
        for features in X:
            pred, prob = self._custom_bayesian_predict(features)
            custom_predictions.append(pred)
            custom_probabilities.append(prob)
        
        # Kombinacja predykcji (ważona średnia)
        if len(predictions) > 0:
            # Średnia ważona: 70% modeli Naive Bayes, 30% własny model
            final_pred = (0.7 * np.array(predictions) + 0.3 * np.array(custom_predictions))
            final_prob = (0.7 * np.array(probabilities) + 0.3 * np.array(custom_probabilities))
            
            return (final_pred > 0.5).astype(int), final_prob
        else:
            return np.array(custom_predictions), np.array(custom_probabilities)
    
    def _custom_bayesian_predict(self, features: np.ndarray) -> Tuple[int, float]:
        """
        Predykcja z własnego modelu bayesowskiego
        
        Args:
            features: Cechy do predykcji
            
        Returns:
            Tuple: (predykcja, prawdopodobieństwo)
        """
        if self.likelihoods is None or self.class_priors is None:
            return 0, 0.5
        
        # Obliczenie prawdopodobieństw a posteriori dla każdej klasy
        posterior_probs = {}
        
        for class_label, prior in self.class_priors.items():
            likelihood_params = self.likelihoods[class_label]
            
            # Obliczenie prawdopodobieństwa warunkowego (likelihood)
            likelihood = 1.0
            for i, feature_value in enumerate(features):
                mean = likelihood_params['means'][i]
                std = likelihood_params['stds'][i]
                
                # Prawdopodobieństwo z rozkładu normalnego
                prob = self._gaussian_probability(feature_value, mean, std)
                likelihood *= prob
            
            # Prawdopodobieństwo a posteriori (reguła Bayesa)
            posterior_probs[class_label] = prior * likelihood
        
        # Normalizacja prawdopodobieństw
        total_prob = sum(posterior_probs.values())
        if total_prob > 0:
            for class_label in posterior_probs:
                posterior_probs[class_label] /= total_prob
        
        # Predykcja
        predicted_class = max(posterior_probs.keys(), key=lambda x: posterior_probs[x])
        probability = posterior_probs.get(1, 0.0)  # Prawdopodobieństwo klasy phishing
        
        return predicted_class, probability
    
    def _gaussian_probability(self, x: float, mean: float, std: float) -> float:
        """
        Obliczenie prawdopodobieństwa z rozkładu normalnego
        
        Args:
            x: Wartość
            mean: Średnia
            std: Odchylenie standardowe
            
        Returns:
            float: Prawdopodobieństwo
        """
        if std == 0:
            return 1.0 if x == mean else 0.0
        
        # Funkcja gęstości prawdopodobieństwa rozkładu normalnego
        exponent = -0.5 * ((x - mean) / std) ** 2
        probability = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(exponent)
        
        return max(probability, 1e-10)  # Minimalna wartość aby uniknąć zera
    
    def bayesian_network_predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predykcja z sieci bayesowskiej (uproszczona)
        
        Args:
            X: Dane wejściowe
            
        Returns:
            Tuple: (predykcje, prawdopodobieństwa)
        """
        print("Predykcja z sieci bayesowskiej...")
        
        predictions = []
        probabilities = []
        
        for features in X:
            # Uproszczona sieć bayesowska z zależnościami między cechami
            prob = self._bayesian_network_probability(features)
            pred = 1 if prob > 0.5 else 0
            
            predictions.append(pred)
            probabilities.append(prob)
        
        return np.array(predictions), np.array(probabilities)
    
    def _bayesian_network_probability(self, features: np.ndarray) -> float:
        """
        Obliczenie prawdopodobieństwa z sieci bayesowskiej
        
        Args:
            features: Cechy
            
        Returns:
            float: Prawdopodobieństwo phishing
        """
        # Uproszczona sieć bayesowska z zależnościami
        # Cechy: [długość_tekstu, słowa_kluczowe, url_count, sentyment, ...]
        
        # Prawdopodobieństwa bazowe
        p_phishing = 0.5  # Prawdopodobieństwo a priori
        
        # Prawdopodobieństwa warunkowe
        p_length_given_phishing = 0.7 if features[0] > 100 else 0.3
        p_keywords_given_phishing = 0.8 if features[1] > 0.1 else 0.2
        p_urls_given_phishing = 0.9 if features[2] > 0 else 0.1
        p_sentiment_given_phishing = 0.6 if abs(features[3]) > 0.3 else 0.4
        
        # Obliczenie prawdopodobieństwa a posteriori
        # P(phishing | features) = P(features | phishing) * P(phishing) / P(features)
        
        # Prawdopodobieństwo warunkowe wszystkich cech
        p_features_given_phishing = (
            p_length_given_phishing *
            p_keywords_given_phishing *
            p_urls_given_phishing *
            p_sentiment_given_phishing
        )
        
        # Prawdopodobieństwo warunkowe dla nie-phishing (uproszczone)
        p_features_given_safe = 0.1
        
        # Prawdopodobieństwo wszystkich cech
        p_features = (
            p_features_given_phishing * p_phishing +
            p_features_given_safe * (1 - p_phishing)
        )
        
        # Prawdopodobieństwo a posteriori
        if p_features > 0:
            p_phishing_given_features = (p_features_given_phishing * p_phishing) / p_features
        else:
            p_phishing_given_features = 0.5
        
        return p_phishing_given_features
    
    def probabilistic_graphical_model(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predykcja z probabilistycznego modelu graficznego
        
        Args:
            X: Dane wejściowe
            
        Returns:
            Tuple: (predykcje, prawdopodobieństwa)
        """
        print("Predykcja z probabilistycznego modelu graficznego...")
        
        predictions = []
        probabilities = []
        
        for features in X:
            # Uproszczony model graficzny
            prob = self._graphical_model_probability(features)
            pred = 1 if prob > 0.5 else 0
            
            predictions.append(pred)
            probabilities.append(prob)
        
        return np.array(predictions), np.array(probabilities)
    
    def _graphical_model_probability(self, features: np.ndarray) -> float:
        """
        Obliczenie prawdopodobieństwa z modelu graficznego
        
        Args:
            features: Cechy
            
        Returns:
            float: Prawdopodobieństwo phishing
        """
        # Uproszczony model graficzny z węzłami i krawędziami
        # Węzły: [Tekst, URL, Sentyment, Słowa_kluczowe]
        # Krawędzie: zależności między węzłami
        
        # Prawdopodobieństwa węzłów
        p_text = 0.6 if features[0] > 50 else 0.3
        p_url = 0.8 if features[2] > 0 else 0.2
        p_sentiment = 0.7 if abs(features[3]) > 0.2 else 0.4
        p_keywords = 0.9 if features[1] > 0.05 else 0.3
        
        # Zależności między węzłami (krawędzie)
        # Jeśli URL jest podejrzany, zwiększa prawdopodobieństwo phishing
        if p_url > 0.7:
            p_text *= 1.2
            p_keywords *= 1.1
        
        # Jeśli sentyment jest silny, wpływa na inne węzły
        if p_sentiment > 0.6:
            p_text *= 1.1
            p_url *= 1.1
        
        # Obliczenie prawdopodobieństwa końcowego
        # Średnia ważona wszystkich węzłów
        weights = [0.3, 0.4, 0.2, 0.1]  # Wagi węzłów
        final_prob = (
            weights[0] * p_text +
            weights[1] * p_url +
            weights[2] * p_sentiment +
            weights[3] * p_keywords
        )
        
        return min(final_prob, 1.0)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Zwraca ważność cech w modelu bayesowskim
        
        Returns:
            Dict: Słownik z ważnością cech
        """
        if self.feature_names is None:
            return {}
        
        # Użycie modelu MultinomialNB do oceny ważności cech
        if 'multinomial_nb' in self.models:
            model = self.models['multinomial_nb']
            if hasattr(model, 'feature_log_prob_'):
                # Logarytm prawdopodobieństw cech
                log_probs = model.feature_log_prob_
                
                # Różnica między klasami
                feature_importance = log_probs[1] - log_probs[0]
                
                # Konwersja na słownik
                importance_dict = {}
                for i, importance in enumerate(feature_importance):
                    if i < len(self.feature_names):
                        importance_dict[self.feature_names[i]] = importance
                
                return importance_dict
        
        return {}
    
    def save_model(self, save_path: str = "models/bayesian_system.pkl"):
        """Zapisywanie modelu"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        model_data = {
            'models': self.models,
            'vectorizer': self.vectorizer,
            'feature_names': self.feature_names,
            'class_priors': self.class_priors,
            'likelihoods': self.likelihoods
        }
        
        joblib.dump(model_data, save_path)
        print(f"Model bayesowski zapisany w: {save_path}")
    
    def load_model(self, load_path: str = "models/bayesian_system.pkl"):
        """Ładowanie modelu"""
        if os.path.exists(load_path):
            model_data = joblib.load(load_path)
            
            self.models = model_data['models']
            self.vectorizer = model_data['vectorizer']
            self.feature_names = model_data['feature_names']
            self.class_priors = model_data['class_priors']
            self.likelihoods = model_data['likelihoods']
            
            print(f"Model bayesowski załadowany z: {load_path}")
        else:
            print(f"Plik modelu nie istnieje: {load_path}")
    
    def explain_prediction(self, features: np.ndarray) -> Dict[str, Any]:
        """
        Wyjaśnienie predykcji bayesowskiej
        
        Args:
            features: Cechy do analizy
            
        Returns:
            Dict: Wyjaśnienie predykcji
        """
        explanation = {
            'class_priors': self.class_priors,
            'feature_contributions': {},
            'final_probability': 0.0,
            'prediction': 0
        }
        
        if self.likelihoods is not None:
            # Obliczenie wkładu każdej cechy
            for i, feature_value in enumerate(features):
                if i < len(features):
                    contribution = 0
                    for class_label, likelihood_params in self.likelihoods.items():
                        mean = likelihood_params['means'][i]
                        std = likelihood_params['stds'][i]
                        prob = self._gaussian_probability(feature_value, mean, std)
                        contribution += prob * self.class_priors.get(class_label, 0)
                    
                    explanation['feature_contributions'][f'feature_{i}'] = {
                        'value': feature_value,
                        'contribution': contribution
                    }
            
            # Obliczenie prawdopodobieństwa końcowego
            pred, prob = self._custom_bayesian_predict(features)
            explanation['final_probability'] = prob
            explanation['prediction'] = pred
        
        return explanation 