"""
Plik konfiguracyjny dla systemu wykrywania phishing
"""

import os
from pathlib import Path

# Ścieżki do katalogów
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"

# Tworzenie katalogów jeśli nie istnieją
for directory in [DATA_DIR, MODELS_DIR, RESULTS_DIR, LOGS_DIR]:
    directory.mkdir(exist_ok=True)

# Konfiguracja modeli ML
ML_CONFIG = {
    'random_forest': {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'random_state': 42
    },
    'svm': {
        'C': [0.1, 1, 10, 100],
        'kernel': ['rbf', 'linear'],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
        'random_state': 42
    },
    'neural_network': {
        'hidden_layer_sizes': [(50,), (100,), (50, 25), (100, 50)],
        'activation': ['relu', 'tanh'],
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate': ['constant', 'adaptive'],
        'max_iter': 500,
        'random_state': 42
    },
    'gradient_boosting': {
        'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.1, 0.2],
        'max_depth': [3, 5, 7],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'random_state': 42
    }
}

# Konfiguracja algorytmów ewolucyjnych
EVOLUTIONARY_CONFIG = {
    'population_size': 50,
    'generations': 30,
    'crossover_probability': 0.7,
    'mutation_probability': 0.2,
    'tournament_size': 3,
    'elite_size': 5
}

# Konfiguracja systemu regułowego
RULE_SYSTEM_CONFIG = {
    'threshold': 0.6,
    'rules': {
        'phishing_keywords': {'weight': 0.3},
        'suspicious_urls': {'weight': 0.4},
        'urgency_language': {'weight': 0.2},
        'emotional_manipulation': {'weight': 0.15},
        'grammar_errors': {'weight': 0.1},
        'suspicious_formatting': {'weight': 0.1},
        'domain_mismatch': {'weight': 0.25},
        'text_length': {'weight': 0.05}
    }
}

# Konfiguracja systemu bayesowskiego
BAYESIAN_CONFIG = {
    'vectorizer': {
        'max_features': 1000,
        'ngram_range': (1, 2),
        'stop_words': 'english',
        'min_df': 2,
        'max_df': 0.95
    },
    'models': ['gaussian_nb', 'multinomial_nb', 'bernoulli_nb'],
    'ensemble_weights': {
        'naive_bayes': 0.7,
        'custom_bayesian': 0.3
    }
}

# Konfiguracja ekstrakcji cech
FEATURE_CONFIG = {
    'phishing_keywords': [
        'password', 'account', 'verify', 'confirm', 'update', 'secure',
        'login', 'bank', 'credit', 'card', 'social', 'security', 'ssn',
        'urgent', 'immediate', 'suspended', 'blocked', 'expired',
        'click', 'link', 'download', 'free', 'offer', 'limited',
        'winner', 'prize', 'lottery', 'inheritance', 'refund',
        'paypal', 'ebay', 'amazon', 'apple', 'microsoft', 'google'
    ],
    'suspicious_domains': [
        'bit.ly', 'tinyurl.com', 'goo.gl', 't.co', 'is.gd',
        'v.gd', 'ow.ly', 'su.pr', 'twurl.nl', 'snipurl.com'
    ],
    'urgency_words': [
        'urgent', 'immediate', 'now', 'quickly', 'hurry', 'fast',
        'limited time', 'expires', 'deadline', 'suspended', 'blocked',
        'verify now', 'confirm immediately', 'update required'
    ],
    'emotional_words': [
        'fear', 'scared', 'worried', 'concerned', 'anxious',
        'excited', 'happy', 'thrilled', 'amazing', 'incredible',
        'shocked', 'surprised', 'unbelievable', 'fantastic'
    ]
}

# Konfiguracja aplikacji webowej
WEB_APP_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': True,
    'title': 'System Wykrywania Phishing',
    'theme': 'bootstrap'
}

# Konfiguracja logowania
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'date_format': '%Y-%m-%d %H:%M:%S',
    'file': LOGS_DIR / 'phishing_detection.log'
}

# Konfiguracja ewaluacji
EVALUATION_CONFIG = {
    'metrics': ['accuracy', 'precision', 'recall', 'f1', 'auc'],
    'cv_folds': 5,
    'test_size': 0.2,
    'random_state': 42,
    'stratify': True
}

# Konfiguracja danych
DATA_CONFIG = {
    'synthetic_data': {
        'phishing_samples': 15,
        'safe_samples': 15,
        'test_size': 0.2,
        'random_state': 42
    },
    'feature_scaling': True,
    'feature_selection': False,
    'cross_validation': True
}

# Konfiguracja modeli do zapisu
MODEL_SAVE_CONFIG = {
    'format': 'joblib',
    'compress': True,
    'include_metadata': True,
    'version': '1.0.0'
}

# Konfiguracja eksperymentów
EXPERIMENT_CONFIG = {
    'save_results': True,
    'generate_plots': True,
    'save_models': True,
    'export_reports': True,
    'experiment_name': 'phishing_detection_experiment'
}

# Funkcje pomocnicze
def get_model_path(model_name: str) -> Path:
    """Zwraca ścieżkę do modelu"""
    return MODELS_DIR / f"{model_name}_model.pkl"

def get_data_path(filename: str) -> Path:
    """Zwraca ścieżkę do pliku z danymi"""
    return DATA_DIR / filename

def get_results_path(filename: str) -> Path:
    """Zwraca ścieżkę do pliku z wynikami"""
    return RESULTS_DIR / filename

def get_log_path() -> Path:
    """Zwraca ścieżkę do pliku logów"""
    return LOGS_DIR / f"phishing_detection_{os.getenv('EXPERIMENT_NAME', 'default')}.log"

# Konfiguracja środowiska
ENVIRONMENT_CONFIG = {
    'development': {
        'debug': True,
        'log_level': 'DEBUG',
        'save_intermediate_results': True
    },
    'production': {
        'debug': False,
        'log_level': 'WARNING',
        'save_intermediate_results': False
    },
    'testing': {
        'debug': True,
        'log_level': 'INFO',
        'save_intermediate_results': True
    }
}

# Aktualne środowisko
CURRENT_ENVIRONMENT = os.getenv('ENVIRONMENT', 'development')
ENV_CONFIG = ENVIRONMENT_CONFIG.get(CURRENT_ENVIRONMENT, ENVIRONMENT_CONFIG['development'])

print(f"🔧 Konfiguracja załadowana dla środowiska: {CURRENT_ENVIRONMENT}")
print(f"📁 Katalogi:")
print(f"   - Dane: {DATA_DIR}")
print(f"   - Modele: {MODELS_DIR}")
print(f"   - Wyniki: {RESULTS_DIR}")
print(f"   - Logi: {LOGS_DIR}") 