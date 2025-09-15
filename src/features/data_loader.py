"""
Moduł ładowania i przygotowania danych dla wykrywania phishing
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
from typing import Tuple, Optional
import requests
import zipfile
from pathlib import Path

class DataLoader:
    """Klasa do ładowania i przygotowania danych"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_extractor = None
        
    def load_data(self, data_path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Ładowanie danych z pliku lub generowanie syntetycznych
        
        Args:
            data_path: Ścieżka do pliku z danymi
            
        Returns:
            Tuple: (X_train, X_test, y_train, y_test)
        """
        if data_path and os.path.exists(data_path):
            return self._load_from_file(data_path)
        else:
            return self._generate_synthetic_data()
    
    def _load_from_file(self, data_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Ładowanie danych z pliku"""
        # Sprawdzenie rozszerzenia pliku
        if data_path.endswith('.csv'):
            df = pd.read_csv(data_path)
        elif data_path.endswith('.json'):
            df = pd.read_json(data_path)
        elif data_path.endswith('.xlsx'):
            df = pd.read_excel(data_path)
        else:
            raise ValueError(f"Nieobsługiwany format pliku: {data_path}")
        
        # Przygotowanie danych
        return self._prepare_data(df)
    
    def _generate_synthetic_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generowanie syntetycznych danych do testowania"""
        print("Generowanie syntetycznych danych...")
        
        # Przykładowe wiadomości phishing
        phishing_messages = [
            "URGENT: Your account has been suspended. Click here to verify: http://bit.ly/fake-bank",
            "You've won $1,000,000! Claim your prize now: http://tinyurl.com/fake-prize",
            "Your PayPal account needs immediate verification. Login here: http://fake-paypal.com",
            "Security alert: Unusual activity detected. Update your password: http://bit.ly/fake-security",
            "Your credit card has been charged $500. Click to dispute: http://fake-bank.com/dispute",
            "FREE iPhone 14! Limited time offer. Click here: http://tinyurl.com/fake-offer",
            "Your social security number has been compromised. Verify now: http://fake-ssa.gov",
            "Your Amazon order has been cancelled. Click to reorder: http://fake-amazon.com",
            "Your Microsoft account is locked. Unlock here: http://bit.ly/fake-ms",
            "You have an inheritance waiting. Claim now: http://fake-lawyer.com/inheritance",
            "Your Netflix subscription has expired. Renew here: http://fake-netflix.com",
            "Your bank account has been frozen. Verify identity: http://fake-bank.com/verify",
            "You've been selected for a survey. Win $500: http://tinyurl.com/fake-survey",
            "Your email storage is full. Upgrade now: http://fake-email.com/upgrade",
            "Your insurance claim has been approved. Download documents: http://fake-insurance.com"
        ]
        
        # Przykładowe bezpieczne wiadomości
        safe_messages = [
            "Meeting scheduled for tomorrow at 2 PM in conference room A.",
            "Please review the attached quarterly report and provide feedback.",
            "The project deadline has been extended to next Friday.",
            "New office policy regarding remote work has been updated.",
            "Team lunch this Friday at the Italian restaurant downtown.",
            "Please submit your timesheet by end of day Friday.",
            "The server maintenance is scheduled for Sunday at 2 AM.",
            "Your vacation request has been approved for next month.",
            "Please update your contact information in the employee portal.",
            "The company picnic is scheduled for July 15th at Central Park.",
            "Please complete the mandatory training by end of month.",
            "Your performance review is scheduled for next Tuesday.",
            "The office will be closed for Thanksgiving on Thursday and Friday.",
            "Please submit your expense reports by the 15th of each month.",
            "The annual company meeting is scheduled for December 10th."
        ]
        
        # Tworzenie DataFrame
        data = []
        
        # Dodanie wiadomości phishing (etykieta 1)
        for message in phishing_messages:
            data.append({'text': message, 'label': 1})
        
        # Dodanie bezpiecznych wiadomości (etykieta 0)
        for message in safe_messages:
            data.append({'text': message, 'label': 0})
        
        df = pd.DataFrame(data)
        
        return self._prepare_data(df)
    
    def _prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Przygotowanie danych do trenowania"""
        # Sprawdzenie kolumn
        if 'text' not in df.columns or 'label' not in df.columns:
            raise ValueError("DataFrame musi zawierać kolumny 'text' i 'label'")
        
        # Ekstrakcja cech
        from .feature_extractor import FeatureExtractor
        self.feature_extractor = FeatureExtractor()
        
        texts = df['text'].tolist()
        labels = df['label'].values
        
        # Ekstrakcja cech
        features = self.feature_extractor.extract_features(texts)
        
        # Normalizacja cech
        features_scaled = self.scaler.fit_transform(features)
        
        # Podział na zbiory treningowy i testowy
        X_train, X_test, y_train, y_test = train_test_split(
            features_scaled, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        print(f"Rozmiar zbioru treningowego: {X_train.shape}")
        print(f"Rozmiar zbioru testowego: {X_test.shape}")
        print(f"Liczba cech: {X_train.shape[1]}")
        print(f"Rozkład klas w zbiorze treningowym: {np.bincount(y_train)}")
        print(f"Rozkład klas w zbiorze testowym: {np.bincount(y_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def download_sample_data(self, url: str = None, save_path: str = "data/") -> str:
        """
        Pobieranie przykładowych danych
        
        Args:
            url: URL do pobrania danych
            save_path: Ścieżka do zapisu
            
        Returns:
            str: Ścieżka do pobranych danych
        """
        if url is None:
            # Przykładowe URL-e z danymi phishing (można dodać rzeczywiste)
            print("Brak URL do pobrania danych. Używanie syntetycznych danych.")
            return None
        
        # Tworzenie katalogu
        os.makedirs(save_path, exist_ok=True)
        
        try:
            # Pobieranie danych
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            # Zapisywanie pliku
            filename = url.split('/')[-1]
            file_path = os.path.join(save_path, filename)
            
            with open(file_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # Rozpakowanie jeśli to zip
            if filename.endswith('.zip'):
                with zipfile.ZipFile(file_path, 'r') as zip_ref:
                    zip_ref.extractall(save_path)
                os.remove(file_path)  # Usunięcie pliku zip
                
                # Znalezienie rozpakowanego pliku
                for file in os.listdir(save_path):
                    if file.endswith(('.csv', '.json', '.xlsx')):
                        return os.path.join(save_path, file)
            
            return file_path
            
        except Exception as e:
            print(f"Błąd podczas pobierania danych: {e}")
            return None
    
    def get_feature_names(self) -> list:
        """Zwraca nazwy cech"""
        if self.feature_extractor is None:
            from .feature_extractor import FeatureExtractor
            self.feature_extractor = FeatureExtractor()
        
        return self.feature_extractor.get_feature_names()
    
    def save_processed_data(self, X_train: np.ndarray, X_test: np.ndarray, 
                          y_train: np.ndarray, y_test: np.ndarray, 
                          save_path: str = "data/processed/"):
        """Zapisywanie przetworzonych danych"""
        os.makedirs(save_path, exist_ok=True)
        
        # Zapisywanie jako numpy arrays
        np.save(os.path.join(save_path, "X_train.npy"), X_train)
        np.save(os.path.join(save_path, "X_test.npy"), X_test)
        np.save(os.path.join(save_path, "y_train.npy"), y_train)
        np.save(os.path.join(save_path, "y_test.npy"), y_test)
        
        # Zapisywanie nazw cech
        feature_names = self.get_feature_names()
        np.save(os.path.join(save_path, "feature_names.npy"), feature_names)
        
        print(f"Dane zapisane w: {save_path}")
    
    def load_processed_data(self, load_path: str = "data/processed/") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Ładowanie przetworzonych danych"""
        X_train = np.load(os.path.join(load_path, "X_train.npy"))
        X_test = np.load(os.path.join(load_path, "X_test.npy"))
        y_train = np.load(os.path.join(load_path, "y_train.npy"))
        y_test = np.load(os.path.join(load_path, "y_test.npy"))
        
        return X_train, X_test, y_train, y_test 