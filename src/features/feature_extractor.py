"""
Moduł ekstrakcji cech z tekstu dla wykrywania phishing
"""

import re
import numpy as np
import pandas as pd
from typing import List, Dict, Any
from urllib.parse import urlparse
import nltk
from textblob import TextBlob
from collections import Counter

# Pobranie potrzebnych zasobów NLTK
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class FeatureExtractor:
    """Klasa do ekstrakcji cech z tekstu dla wykrywania phishing"""
    
    def __init__(self):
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
        
        self.stop_words = set(nltk.corpus.stopwords.words('english'))
    
    def extract_features(self, texts: List[str]) -> np.ndarray:
        """
        Ekstrakcja cech z listy tekstów
        
        Args:
            texts: Lista tekstów do analizy
            
        Returns:
            np.ndarray: Macierz cech
        """
        features = []
        
        for text in texts:
            text_features = self._extract_text_features(text)
            features.append(text_features)
        
        return np.array(features)
    
    def _extract_text_features(self, text: str) -> List[float]:
        """
        Ekstrakcja cech z pojedynczego tekstu
        
        Args:
            text: Tekst do analizy
            
        Returns:
            List[float]: Lista cech
        """
        features = []
        
        # 1. Cechy długości tekstu
        features.extend(self._length_features(text))
        
        # 2. Cechy słów kluczowych
        features.extend(self._keyword_features(text))
        
        # 3. Cechy URL
        features.extend(self._url_features(text))
        
        # 4. Cechy językowe
        features.extend(self._linguistic_features(text))
        
        # 5. Cechy stylistyczne
        features.extend(self._stylistic_features(text))
        
        # 6. Cechy emocjonalne
        features.extend(self._sentiment_features(text))
        
        # 7. Cechy statystyczne
        features.extend(self._statistical_features(text))
        
        return features
    
    def _length_features(self, text: str) -> List[float]:
        """Cechy związane z długością tekstu"""
        features = []
        
        # Długość całkowita
        features.append(len(text))
        
        # Długość bez spacji
        features.append(len(text.replace(' ', '')))
        
        # Liczba słów
        words = text.split()
        features.append(len(words))
        
        # Średnia długość słowa
        if words:
            avg_word_length = np.mean([len(word) for word in words])
        else:
            avg_word_length = 0
        features.append(avg_word_length)
        
        # Liczba zdań
        sentences = nltk.sent_tokenize(text)
        features.append(len(sentences))
        
        # Średnia długość zdania
        if sentences:
            avg_sentence_length = np.mean([len(sent.split()) for sent in sentences])
        else:
            avg_sentence_length = 0
        features.append(avg_sentence_length)
        
        return features
    
    def _keyword_features(self, text: str) -> List[float]:
        """Cechy związane ze słowami kluczowymi phishing"""
        features = []
        text_lower = text.lower()
        words = text_lower.split()
        
        # Liczba słów kluczowych phishing
        phishing_count = sum(1 for word in words if word in self.phishing_keywords)
        features.append(phishing_count)
        
        # Procent słów kluczowych
        if words:
            phishing_ratio = phishing_count / len(words)
        else:
            phishing_ratio = 0
        features.append(phishing_ratio)
        
        # Liczba unikalnych słów kluczowych
        unique_phishing = len(set(words) & set(self.phishing_keywords))
        features.append(unique_phishing)
        
        # Częstotliwość słów kluczowych
        word_freq = Counter(words)
        phishing_freq = sum(word_freq.get(word, 0) for word in self.phishing_keywords)
        features.append(phishing_freq)
        
        return features
    
    def _url_features(self, text: str) -> List[float]:
        """Cechy związane z URL-ami"""
        features = []
        
        # Znajdowanie URL-i
        url_pattern = r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        urls = re.findall(url_pattern, text)
        
        # Liczba URL-i
        features.append(len(urls))
        
        # Analiza każdego URL
        suspicious_url_count = 0
        ip_url_count = 0
        long_url_count = 0
        
        for url in urls:
            try:
                parsed = urlparse(url)
                
                # Sprawdzenie podejrzanych domen
                if any(domain in parsed.netloc for domain in self.suspicious_domains):
                    suspicious_url_count += 1
                
                # Sprawdzenie IP zamiast domeny
                if re.match(r'^\d+\.\d+\.\d+\.\d+$', parsed.netloc):
                    ip_url_count += 1
                
                # Sprawdzenie długiego URL
                if len(url) > 100:
                    long_url_count += 1
                    
            except:
                pass
        
        features.extend([suspicious_url_count, ip_url_count, long_url_count])
        
        return features
    
    def _linguistic_features(self, text: str) -> List[float]:
        """Cechy językowe"""
        features = []
        
        # Tokenizacja
        tokens = nltk.word_tokenize(text.lower())
        
        # Liczba unikalnych słów
        unique_words = len(set(tokens))
        features.append(unique_words)
        
        # Współczynnik różnorodności leksykalnej (TTR)
        if tokens:
            ttr = unique_words / len(tokens)
        else:
            ttr = 0
        features.append(ttr)
        
        # Liczba słów stop
        stop_words_count = sum(1 for token in tokens if token in self.stop_words)
        features.append(stop_words_count)
        
        # Procent słów stop
        if tokens:
            stop_words_ratio = stop_words_count / len(tokens)
        else:
            stop_words_ratio = 0
        features.append(stop_words_ratio)
        
        # Liczba wielkich liter
        uppercase_count = sum(1 for char in text if char.isupper())
        features.append(uppercase_count)
        
        # Procent wielkich liter
        if text:
            uppercase_ratio = uppercase_count / len(text)
        else:
            uppercase_ratio = 0
        features.append(uppercase_ratio)
        
        return features
    
    def _stylistic_features(self, text: str) -> List[float]:
        """Cechy stylistyczne"""
        features = []
        
        # Liczba wykrzykników
        exclamation_count = text.count('!')
        features.append(exclamation_count)
        
        # Liczba znaków zapytania
        question_count = text.count('?')
        features.append(question_count)
        
        # Liczba kropek
        dot_count = text.count('.')
        features.append(dot_count)
        
        # Liczba przecinków
        comma_count = text.count(',')
        features.append(comma_count)
        
        # Liczba dwukropków
        colon_count = text.count(':')
        features.append(colon_count)
        
        # Liczba średników
        semicolon_count = text.count(';')
        features.append(semicolon_count)
        
        # Liczba cudzysłowów
        quote_count = text.count('"') + text.count("'")
        features.append(quote_count)
        
        # Liczba nawiasów
        bracket_count = text.count('(') + text.count(')')
        features.append(bracket_count)
        
        # Liczba symboli walut
        currency_count = len(re.findall(r'[\$€£¥]', text))
        features.append(currency_count)
        
        # Liczba cyfr
        digit_count = len(re.findall(r'\d', text))
        features.append(digit_count)
        
        return features
    
    def _sentiment_features(self, text: str) -> List[float]:
        """Cechy sentymentu"""
        features = []
        
        try:
            blob = TextBlob(text)
            
            # Polaryzacja (sentiment)
            features.append(blob.sentiment.polarity)
            
            # Subiektywność
            features.append(blob.sentiment.subjectivity)
            
        except:
            features.extend([0.0, 0.0])
        
        return features
    
    def _statistical_features(self, text: str) -> List[float]:
        """Cechy statystyczne"""
        features = []
        
        # Entropia znaków
        if text:
            char_freq = Counter(text)
            total_chars = len(text)
            entropy = -sum((freq/total_chars) * np.log2(freq/total_chars) 
                          for freq in char_freq.values())
        else:
            entropy = 0
        features.append(entropy)
        
        # Entropia słów
        words = text.split()
        if words:
            word_freq = Counter(words)
            total_words = len(words)
            word_entropy = -sum((freq/total_words) * np.log2(freq/total_words) 
                               for freq in word_freq.values())
        else:
            word_entropy = 0
        features.append(word_entropy)
        
        # Współczynnik zmienności długości słów
        if words:
            word_lengths = [len(word) for word in words]
            cv = np.std(word_lengths) / np.mean(word_lengths) if np.mean(word_lengths) > 0 else 0
        else:
            cv = 0
        features.append(cv)
        
        return features
    
    def get_feature_names(self) -> List[str]:
        """Zwraca nazwy wszystkich cech"""
        feature_names = []
        
        # Nazwy cech długości
        feature_names.extend([
            'text_length', 'text_length_no_spaces', 'word_count', 
            'avg_word_length', 'sentence_count', 'avg_sentence_length'
        ])
        
        # Nazwy cech słów kluczowych
        feature_names.extend([
            'phishing_keyword_count', 'phishing_keyword_ratio',
            'unique_phishing_keywords', 'phishing_keyword_frequency'
        ])
        
        # Nazwy cech URL
        feature_names.extend([
            'url_count', 'suspicious_url_count', 'ip_url_count', 'long_url_count'
        ])
        
        # Nazwy cech językowych
        feature_names.extend([
            'unique_words', 'lexical_diversity', 'stop_words_count',
            'stop_words_ratio', 'uppercase_count', 'uppercase_ratio'
        ])
        
        # Nazwy cech stylistycznych
        feature_names.extend([
            'exclamation_count', 'question_count', 'dot_count', 'comma_count',
            'colon_count', 'semicolon_count', 'quote_count', 'bracket_count',
            'currency_count', 'digit_count'
        ])
        
        # Nazwy cech sentymentu
        feature_names.extend(['sentiment_polarity', 'sentiment_subjectivity'])
        
        # Nazwy cech statystycznych
        feature_names.extend([
            'char_entropy', 'word_entropy', 'word_length_cv'
        ])
        
        return feature_names 