"""
System regułowy do wykrywania phishing
"""

import numpy as np
import re
from typing import List, Dict, Any, Tuple
from urllib.parse import urlparse
import nltk
from textblob import TextBlob

class RuleBasedSystem:
    """System regułowy do wykrywania phishing"""
    
    def __init__(self):
        self.rules = []
        self.weights = {}
        self.threshold = 0.6
        self.phishing_keywords = [
            'password', 'account', 'verify', 'confirm', 'update', 'secure',
            'login', 'bank', 'credit', 'card', 'social', 'security', 'ssn',
            'urgent', 'immediate', 'suspended', 'blocked', 'expired',
            'click', 'link', 'download', 'free', 'offer', 'limited',
            'winner', 'prize', 'lottery', 'inheritance', 'refund',
            'paypal', 'ebay', 'amazon', 'apple', 'microsoft', 'google'
        ]
        
        self.suspicious_domains = [
            'bit.ly', 'tinyurl.com', 'goo.gl', 't.co', 'is.gd',
            'v.gd', 'ow.ly', 'su.pr', 'twurl.nl', 'snipurl.com'
        ]
        
        self.initialize_rules()
    
    def initialize_rules(self):
        """Inicjalizacja reguł ekspertowych"""
        
        # Reguły związane ze słowami kluczowymi
        self.rules.append({
            'name': 'phishing_keywords',
            'description': 'Obecność słów kluczowych phishing',
            'function': self._check_phishing_keywords,
            'weight': 0.3
        })
        
        # Reguły związane z URL-ami
        self.rules.append({
            'name': 'suspicious_urls',
            'description': 'Podejrzane URL-e',
            'function': self._check_suspicious_urls,
            'weight': 0.4
        })
        
        # Reguły związane z językiem
        self.rules.append({
            'name': 'urgency_language',
            'description': 'Język pilności i presji',
            'function': self._check_urgency_language,
            'weight': 0.2
        })
        
        # Reguły związane z emocjami
        self.rules.append({
            'name': 'emotional_manipulation',
            'description': 'Manipulacja emocjonalna',
            'function': self._check_emotional_manipulation,
            'weight': 0.15
        })
        
        # Reguły związane z gramatyką
        self.rules.append({
            'name': 'grammar_errors',
            'description': 'Błędy gramatyczne i ortograficzne',
            'function': self._check_grammar_errors,
            'weight': 0.1
        })
        
        # Reguły związane z formatowaniem
        self.rules.append({
            'name': 'suspicious_formatting',
            'description': 'Podejrzane formatowanie',
            'function': self._check_suspicious_formatting,
            'weight': 0.1
        })
        
        # Reguły związane z domenami
        self.rules.append({
            'name': 'domain_mismatch',
            'description': 'Niezgodność domen',
            'function': self._check_domain_mismatch,
            'weight': 0.25
        })
        
        # Reguły związane z długością
        self.rules.append({
            'name': 'text_length',
            'description': 'Długość tekstu',
            'function': self._check_text_length,
            'weight': 0.05
        })
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Trenowanie systemu regułowego (dostrajanie wag)
        
        Args:
            X_train: Dane treningowe
            y_train: Etykiety treningowe
        """
        print("Trenowanie systemu regułowego...")
        
        # Dostrajanie wag reguł na podstawie danych treningowych
        self._optimize_weights(X_train, y_train)
        
        # Dostrajanie progu decyzyjnego
        self._optimize_threshold(X_train, y_train)
        
        print("Trenowanie systemu regułowego zakończone")
    
    def _optimize_weights(self, X_train: np.ndarray, y_train: np.ndarray):
        """Optymalizacja wag reguł"""
        # Uproszczona optymalizacja - w rzeczywistości można użyć algorytmów optymalizacji
        # Tutaj używamy prostego dostrajania na podstawie skuteczności reguł
        
        rule_scores = {}
        
        for rule in self.rules:
            correct_predictions = 0
            total_predictions = 0
            
            for i in range(min(100, len(X_train))):  # Próbka dla szybkości
                features = X_train[i]
                text = self._features_to_text(features)  # Konwersja cech z powrotem na tekst
                
                score = rule['function'](text)
                prediction = 1 if score > 0.5 else 0
                
                if prediction == y_train[i]:
                    correct_predictions += 1
                total_predictions += 1
            
            if total_predictions > 0:
                accuracy = correct_predictions / total_predictions
                rule_scores[rule['name']] = accuracy
                
                # Dostosowanie wagi na podstawie skuteczności
                if accuracy > 0.7:
                    rule['weight'] *= 1.2
                elif accuracy < 0.3:
                    rule['weight'] *= 0.8
        
        # Normalizacja wag
        total_weight = sum(rule['weight'] for rule in self.rules)
        for rule in self.rules:
            rule['weight'] /= total_weight
    
    def _optimize_threshold(self, X_train: np.ndarray, y_train: np.ndarray):
        """Optymalizacja progu decyzyjnego"""
        best_threshold = 0.5
        best_f1 = 0
        
        for threshold in np.arange(0.1, 1.0, 0.05):
            predictions = []
            for i in range(min(100, len(X_train))):
                features = X_train[i]
                text = self._features_to_text(features)
                score = self._calculate_score(text)
                predictions.append(1 if score > threshold else 0)
            
            # Obliczenie F1-score
            from sklearn.metrics import f1_score
            f1 = f1_score(y_train[:len(predictions)], predictions, zero_division=0)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        self.threshold = best_threshold
        print(f"Optymalny próg: {best_threshold:.3f} (F1: {best_f1:.3f})")
    
    def _features_to_text(self, features: np.ndarray) -> str:
        """Konwersja cech z powrotem na tekst (uproszczona)"""
        # W rzeczywistości ta konwersja byłaby bardziej skomplikowana
        # Tutaj zwracamy przykładowy tekst na podstawie cech
        if features[1] > 50:  # Długość tekstu
            return "URGENT: Your account has been suspended. Click here to verify: http://bit.ly/fake-bank"
        else:
            return "Meeting scheduled for tomorrow at 2 PM in conference room A."
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predykcja dla danych wejściowych
        
        Args:
            X: Dane wejściowe
            
        Returns:
            Tuple: (predykcje, pewności)
        """
        predictions = []
        confidences = []
        
        for features in X:
            # Konwersja cech na tekst (uproszczona)
            text = self._features_to_text(features)
            
            # Obliczenie wyniku
            score = self._calculate_score(text)
            
            # Predykcja
            prediction = 1 if score > self.threshold else 0
            predictions.append(prediction)
            
            # Pewność (odległość od progu)
            confidence = abs(score - self.threshold)
            confidences.append(confidence)
        
        return np.array(predictions), np.array(confidences)
    
    def _calculate_score(self, text: str) -> float:
        """
        Obliczenie wyniku na podstawie reguł
        
        Args:
            text: Tekst do analizy
            
        Returns:
            float: Wynik (0-1)
        """
        total_score = 0
        total_weight = 0
        
        for rule in self.rules:
            rule_score = rule['function'](text)
            weight = rule['weight']
            
            total_score += rule_score * weight
            total_weight += weight
        
        if total_weight > 0:
            return total_score / total_weight
        else:
            return 0.0
    
    def _check_phishing_keywords(self, text: str) -> float:
        """Sprawdzenie słów kluczowych phishing"""
        text_lower = text.lower()
        words = text_lower.split()
        
        if not words:
            return 0.0
        
        # Liczba słów kluczowych
        keyword_count = sum(1 for word in words if word in self.phishing_keywords)
        
        # Procent słów kluczowych
        keyword_ratio = keyword_count / len(words)
        
        # Normalizacja do zakresu 0-1
        return min(keyword_ratio * 10, 1.0)
    
    def _check_suspicious_urls(self, text: str) -> float:
        """Sprawdzenie podejrzanych URL-i"""
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        urls = re.findall(url_pattern, text)
        
        if not urls:
            return 0.0
        
        suspicious_count = 0
        
        for url in urls:
            try:
                parsed = urlparse(url)
                
                # Sprawdzenie podejrzanych domen
                if any(domain in parsed.netloc for domain in self.suspicious_domains):
                    suspicious_count += 1
                
                # Sprawdzenie IP zamiast domeny
                if re.match(r'^\d+\.\d+\.\d+\.\d+$', parsed.netloc):
                    suspicious_count += 1
                
                # Sprawdzenie długiego URL
                if len(url) > 100:
                    suspicious_count += 1
                    
            except:
                suspicious_count += 1
        
        return min(suspicious_count / len(urls), 1.0)
    
    def _check_urgency_language(self, text: str) -> float:
        """Sprawdzenie języka pilności"""
        urgency_words = [
            'urgent', 'immediate', 'now', 'quickly', 'hurry', 'fast',
            'limited time', 'expires', 'deadline', 'suspended', 'blocked',
            'verify now', 'confirm immediately', 'update required'
        ]
        
        text_lower = text.lower()
        urgency_count = sum(1 for word in urgency_words if word in text_lower)
        
        # Normalizacja
        return min(urgency_count * 0.2, 1.0)
    
    def _check_emotional_manipulation(self, text: str) -> float:
        """Sprawdzenie manipulacji emocjonalnej"""
        emotional_words = [
            'fear', 'scared', 'worried', 'concerned', 'anxious',
            'excited', 'happy', 'thrilled', 'amazing', 'incredible',
            'shocked', 'surprised', 'unbelievable', 'fantastic'
        ]
        
        text_lower = text.lower()
        emotional_count = sum(1 for word in emotional_words if word in text_lower)
        
        # Analiza sentymentu
        try:
            blob = TextBlob(text)
            sentiment_intensity = abs(blob.sentiment.polarity)
        except:
            sentiment_intensity = 0
        
        # Kombinacja słów emocjonalnych i intensywności sentymentu
        score = (emotional_count * 0.1) + (sentiment_intensity * 0.5)
        return min(score, 1.0)
    
    def _check_grammar_errors(self, text: str) -> float:
        """Sprawdzenie błędów gramatycznych"""
        # Uproszczona detekcja błędów
        common_errors = [
            'ur', 'u', 'r', 'y', 'yr', 'ur', 'u r', 'y r',
            'plz', 'pls', 'thx', 'tnx', 'thnx', 'tnks',
            'gr8', 'b4', '2day', '2morrow', '2nite'
        ]
        
        text_lower = text.lower()
        error_count = sum(1 for error in common_errors if error in text_lower)
        
        # Sprawdzenie wielkich liter w środku słów
        mixed_case_words = re.findall(r'\b[A-Z][a-z]*[A-Z][a-z]*\b', text)
        error_count += len(mixed_case_words)
        
        # Normalizacja
        return min(error_count * 0.1, 1.0)
    
    def _check_suspicious_formatting(self, text: str) -> float:
        """Sprawdzenie podejrzanego formatowania"""
        score = 0
        
        # Nadmierne użycie wykrzykników
        exclamation_count = text.count('!')
        if exclamation_count > 3:
            score += 0.3
        
        # Nadmierne użycie wielkich liter
        uppercase_ratio = sum(1 for char in text if char.isupper()) / len(text) if text else 0
        if uppercase_ratio > 0.3:
            score += 0.3
        
        # Użycie symboli walut
        currency_symbols = len(re.findall(r'[\$€£¥]', text))
        if currency_symbols > 2:
            score += 0.2
        
        # Użycie cyfr
        digit_count = len(re.findall(r'\d', text))
        if digit_count > 5:
            score += 0.2
        
        return min(score, 1.0)
    
    def _check_domain_mismatch(self, text: str) -> float:
        """Sprawdzenie niezgodności domen"""
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        urls = re.findall(url_pattern, text)
        
        if not urls:
            return 0.0
        
        mismatch_count = 0
        
        for url in urls:
            try:
                parsed = urlparse(url)
                domain = parsed.netloc.lower()
                
                # Sprawdzenie czy domena zawiera podejrzane słowa
                suspicious_domain_words = ['bank', 'paypal', 'amazon', 'apple', 'microsoft', 'google']
                if any(word in domain for word in suspicious_domain_words):
                    # Sprawdzenie czy to nie jest oficjalna domena
                    if not any(official in domain for official in ['paypal.com', 'amazon.com', 'apple.com']):
                        mismatch_count += 1
                        
            except:
                mismatch_count += 1
        
        return min(mismatch_count / len(urls), 1.0)
    
    def _check_text_length(self, text: str) -> float:
        """Sprawdzenie długości tekstu"""
        length = len(text)
        
        # Bardzo krótkie teksty mogą być podejrzane
        if length < 20:
            return 0.3
        
        # Bardzo długie teksty mogą być podejrzane
        if length > 1000:
            return 0.2
        
        # Optymalna długość
        return 0.0
    
    def get_rule_explanations(self, text: str) -> Dict[str, float]:
        """
        Zwraca wyjaśnienia reguł dla danego tekstu
        
        Args:
            text: Tekst do analizy
            
        Returns:
            Dict: Słownik z wyjaśnieniami reguł
        """
        explanations = {}
        
        for rule in self.rules:
            score = rule['function'](text)
            explanations[rule['name']] = {
                'score': score,
                'weight': rule['weight'],
                'weighted_score': score * rule['weight'],
                'description': rule['description']
            }
        
        return explanations
    
    def print_rule_explanations(self, text: str):
        """Wyświetlenie wyjaśnień reguł"""
        explanations = self.get_rule_explanations(text)
        total_score = self._calculate_score(text)
        
        print(f"\nAnaliza regułowa dla tekstu: {text[:100]}...")
        print(f"Całkowity wynik: {total_score:.3f}")
        print(f"Próg decyzyjny: {self.threshold:.3f}")
        print(f"Decyzja: {'PHISHING' if total_score > self.threshold else 'BEZPIECZNY'}")
        
        print("\nSzczegółowe wyniki reguł:")
        print("-" * 60)
        
        for rule_name, details in explanations.items():
            print(f"{rule_name:20} | {details['score']:6.3f} | {details['weight']:6.3f} | {details['weighted_score']:6.3f} | {details['description']}")
        
        print("-" * 60) 