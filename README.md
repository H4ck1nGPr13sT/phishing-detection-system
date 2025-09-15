# System Wykrywania Ataków Phishing

## Opis
Zaawansowany system wykrywania ataków phishing wykorzystujący:
- Uczenie maszynowe (Random Forest, SVM, Neural Networks, Gradient Boosting, Logistic Regression, Naive Bayes, Decision Tree)
- Algorytmy ewolucyjne (genetic algorithms)
- System regułowy (rule-based expert system)
- System probabilistyczny (Bayesian system)

## Funkcje
- Analiza tekstu w czasie rzeczywistym
- Wielometodowa detekcja phishing
- Interfejs webowy (Dash)
- Szczegółowa analiza i wizualizacje
- Porównanie zgodności modeli

## Instalacja
```bash
# Utwórz środowisko wirtualne
python -m venv venv
source venv/bin/activate  # Linux/Mac
# lub
venv\Scriptsctivate  # Windows

# Zainstaluj zależności
pip install -r requirements.txt

# Pobierz dane NLTK
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"
```

## Uruchomienie
```bash
# Aplikacja webowa
python main.py --mode web --port 5001

# Trenowanie modeli
python main.py --mode train --data data/phishing_data.csv

# Demo
python run_demo.py --mode quick
```

## Struktura projektu
```
Inzynierka/
├── src/
│   ├── features/          # Ekstrakcja cech
│   ├── ml_models/         # Modele uczenia maszynowego
│   ├── evolutionary/      # Algorytmy ewolucyjne
│   ├── rule_based/        # System regułowy
│   ├── probabilistic/     # System probabilistyczny
│   ├── web_app/          # Aplikacja webowa
│   └── utils/            # Narzędzia pomocnicze
├── data/                 # Dane treningowe
├── models/              # Wytrenowane modele
├── notebooks/           # Jupyter notebooks
├── tests/               # Testy jednostkowe
└── results/             # Wyniki analiz
```

## Autor
System stworzony w ramach pracy inżynierskiej.

## Licencja
MIT License
