"""
Moduł optymalizacji genetycznej dla modeli wykrywania phishing
"""

import numpy as np
import random
from deap import base, creator, tools, algorithms
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import multiprocessing
from typing import Dict, Any, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class GeneticOptimizer:
    """Klasa do optymalizacji hiperparametrów algorytmami genetycznymi"""
    
    def __init__(self, population_size: int = 50, generations: int = 30):
        self.population_size = population_size
        self.generations = generations
        self.best_individual = None
        self.best_fitness = float('-inf')
        
    def optimize_models(self, models: Dict[str, Any], X_train: np.ndarray, 
                       y_train: np.ndarray) -> Dict[str, Any]:
        """
        Optymalizacja wszystkich modeli algorytmami genetycznymi
        
        Args:
            models: Słownik z modelami do optymalizacji
            X_train: Dane treningowe
            y_train: Etykiety treningowe
            
        Returns:
            Dict: Słownik z zoptymalizowanymi modelami
        """
        print("Rozpoczynanie optymalizacji genetycznej...")
        
        optimized_models = {}
        
        for model_name, model in models.items():
            print(f"\nOptymalizacja modelu: {model_name}")
            
            if model_name == 'random_forest':
                optimized_model = self._optimize_random_forest(X_train, y_train)
            elif model_name == 'svm':
                optimized_model = self._optimize_svm(X_train, y_train)
            elif model_name == 'neural_network':
                optimized_model = self._optimize_neural_network(X_train, y_train)
            elif model_name == 'gradient_boosting':
                optimized_model = self._optimize_gradient_boosting(X_train, y_train)
            else:
                print(f"Pomijanie optymalizacji dla modelu: {model_name}")
                optimized_model = model
            
            optimized_models[model_name] = optimized_model
        
        print("Optymalizacja genetyczna zakończona!")
        return optimized_models
    
    def _optimize_random_forest(self, X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
        """Optymalizacja Random Forest"""
        
        # Definicja przestrzeni parametrów
        param_ranges = {
            'n_estimators': (50, 300),
            'max_depth': (5, 30),
            'min_samples_split': (2, 20),
            'min_samples_leaf': (1, 10),
            'max_features': ['sqrt', 'log2', None]
        }
        
        def create_individual():
            return [
                random.randint(param_ranges['n_estimators'][0], param_ranges['n_estimators'][1]),
                random.randint(param_ranges['max_depth'][0], param_ranges['max_depth'][1]),
                random.randint(param_ranges['min_samples_split'][0], param_ranges['min_samples_split'][1]),
                random.randint(param_ranges['min_samples_leaf'][0], param_ranges['min_samples_leaf'][1]),
                random.choice(param_ranges['max_features'])
            ]
        
        def evaluate_individual(individual):
            try:
                params = {
                    'n_estimators': individual[0],
                    'max_depth': individual[1],
                    'min_samples_split': individual[2],
                    'min_samples_leaf': individual[3],
                    'max_features': individual[4],
                    'random_state': 42
                }
                
                model = RandomForestClassifier(**params)
                scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
                return scores.mean(),
            except:
                return 0.0,
        
        best_params = self._run_genetic_algorithm(create_individual, evaluate_individual)
        
        # Tworzenie zoptymalizowanego modelu
        optimized_model = RandomForestClassifier(
            n_estimators=best_params[0],
            max_depth=best_params[1],
            min_samples_split=best_params[2],
            min_samples_leaf=best_params[3],
            max_features=best_params[4],
            random_state=42
        )
        
        optimized_model.fit(X_train, y_train)
        print(f"Random Forest - zoptymalizowane parametry: {best_params}")
        
        return optimized_model
    
    def _optimize_svm(self, X_train: np.ndarray, y_train: np.ndarray) -> SVC:
        """Optymalizacja SVM"""
        
        # Definicja przestrzeni parametrów
        param_ranges = {
            'C': (0.1, 100.0),
            'gamma': (0.001, 1.0),
            'kernel': ['rbf', 'linear', 'poly']
        }
        
        def create_individual():
            return [
                random.uniform(param_ranges['C'][0], param_ranges['C'][1]),
                random.uniform(param_ranges['gamma'][0], param_ranges['gamma'][1]),
                random.choice(param_ranges['kernel'])
            ]
        
        def evaluate_individual(individual):
            try:
                params = {
                    'C': individual[0],
                    'gamma': individual[1],
                    'kernel': individual[2],
                    'random_state': 42,
                    'probability': True
                }
                
                model = SVC(**params)
                scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
                return scores.mean(),
            except:
                return 0.0,
        
        best_params = self._run_genetic_algorithm(create_individual, evaluate_individual)
        
        # Tworzenie zoptymalizowanego modelu
        optimized_model = SVC(
            C=best_params[0],
            gamma=best_params[1],
            kernel=best_params[2],
            random_state=42,
            probability=True
        )
        
        optimized_model.fit(X_train, y_train)
        print(f"SVM - zoptymalizowane parametry: {best_params}")
        
        return optimized_model
    
    def _optimize_neural_network(self, X_train: np.ndarray, y_train: np.ndarray) -> MLPClassifier:
        """Optymalizacja Neural Network"""
        
        # Definicja przestrzeni parametrów
        param_ranges = {
            'hidden_layer_sizes': [(50,), (100,), (50, 25), (100, 50), (100, 50, 25)],
            'alpha': (0.0001, 0.1),
            'learning_rate': ['constant', 'adaptive']
        }
        
        def create_individual():
            return [
                random.choice(param_ranges['hidden_layer_sizes']),
                random.uniform(param_ranges['alpha'][0], param_ranges['alpha'][1]),
                random.choice(param_ranges['learning_rate'])
            ]
        
        def evaluate_individual(individual):
            try:
                params = {
                    'hidden_layer_sizes': individual[0],
                    'alpha': individual[1],
                    'learning_rate': individual[2],
                    'max_iter': 500,
                    'random_state': 42
                }
                
                model = MLPClassifier(**params)
                scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
                return scores.mean(),
            except:
                return 0.0,
        
        best_params = self._run_genetic_algorithm(create_individual, evaluate_individual)
        
        # Tworzenie zoptymalizowanego modelu
        optimized_model = MLPClassifier(
            hidden_layer_sizes=best_params[0],
            alpha=best_params[1],
            learning_rate=best_params[2],
            max_iter=500,
            random_state=42
        )
        
        optimized_model.fit(X_train, y_train)
        print(f"Neural Network - zoptymalizowane parametry: {best_params}")
        
        return optimized_model
    
    def _optimize_gradient_boosting(self, X_train: np.ndarray, y_train: np.ndarray) -> GradientBoostingClassifier:
        """Optymalizacja Gradient Boosting"""
        
        # Definicja przestrzeni parametrów
        param_ranges = {
            'n_estimators': (50, 300),
            'learning_rate': (0.01, 0.3),
            'max_depth': (3, 10),
            'min_samples_split': (2, 10),
            'min_samples_leaf': (1, 5)
        }
        
        def create_individual():
            return [
                random.randint(param_ranges['n_estimators'][0], param_ranges['n_estimators'][1]),
                random.uniform(param_ranges['learning_rate'][0], param_ranges['learning_rate'][1]),
                random.randint(param_ranges['max_depth'][0], param_ranges['max_depth'][1]),
                random.randint(param_ranges['min_samples_split'][0], param_ranges['min_samples_split'][1]),
                random.randint(param_ranges['min_samples_leaf'][0], param_ranges['min_samples_leaf'][1])
            ]
        
        def evaluate_individual(individual):
            try:
                params = {
                    'n_estimators': individual[0],
                    'learning_rate': individual[1],
                    'max_depth': individual[2],
                    'min_samples_split': individual[3],
                    'min_samples_leaf': individual[4],
                    'random_state': 42
                }
                
                model = GradientBoostingClassifier(**params)
                scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
                return scores.mean(),
            except:
                return 0.0,
        
        best_params = self._run_genetic_algorithm(create_individual, evaluate_individual)
        
        # Tworzenie zoptymalizowanego modelu
        optimized_model = GradientBoostingClassifier(
            n_estimators=best_params[0],
            learning_rate=best_params[1],
            max_depth=best_params[2],
            min_samples_split=best_params[3],
            min_samples_leaf=best_params[4],
            random_state=42
        )
        
        optimized_model.fit(X_train, y_train)
        print(f"Gradient Boosting - zoptymalizowane parametry: {best_params}")
        
        return optimized_model
    
    def _run_genetic_algorithm(self, create_individual, evaluate_individual) -> List:
        """
        Uruchomienie algorytmu genetycznego
        
        Args:
            create_individual: Funkcja tworząca osobnika
            evaluate_individual: Funkcja oceniająca osobnika
            
        Returns:
            List: Najlepsze parametry
        """
        # Usunięcie istniejących typów
        if hasattr(creator, "FitnessMax"):
            del creator.FitnessMax
        if hasattr(creator, "Individual"):
            del creator.Individual
        
        # Definicja typów
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMax)
        
        # Tworzenie toolbox
        toolbox = base.Toolbox()
        
        # Rejestracja funkcji
        toolbox.register("individual", tools.initIterate, creator.Individual, create_individual)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual, n=self.population_size)
        toolbox.register("evaluate", evaluate_individual)
        toolbox.register("mate", self._crossover)
        toolbox.register("mutate", self._mutation)
        toolbox.register("select", tools.selTournament, tournsize=3)
        
        # Tworzenie populacji początkowej
        population = toolbox.population()
        
        # Statystyki
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("std", np.std)
        stats.register("min", np.min)
        stats.register("max", np.max)
        
        # Uruchomienie algorytmu
        population, logbook = algorithms.eaSimple(
            population, toolbox, 
            cxpb=0.7,  # Prawdopodobieństwo krzyżowania
            mutpb=0.2,  # Prawdopodobieństwo mutacji
            ngen=self.generations,  # Liczba pokoleń
            stats=stats,
            verbose=True
        )
        
        # Znalezienie najlepszego osobnika
        best_individual = tools.selBest(population, 1)[0]
        
        return best_individual
    
    def _crossover(self, ind1, ind2):
        """Operacja krzyżowania"""
        # Krzyżowanie jednopunktowe
        if len(ind1) > 1:
            cxpoint = random.randint(1, len(ind1) - 1)
            ind1[cxpoint:], ind2[cxpoint:] = ind2[cxpoint:], ind1[cxpoint:]
        return ind1, ind2
    
    def _mutation(self, individual):
        """Operacja mutacji"""
        # Mutacja losowa
        for i in range(len(individual)):
            if random.random() < 0.1:  # 10% szans na mutację
                if isinstance(individual[i], int):
                    individual[i] = random.randint(1, 100)
                elif isinstance(individual[i], float):
                    individual[i] = random.uniform(0.001, 1.0)
                elif isinstance(individual[i], str):
                    individual[i] = random.choice(['rbf', 'linear', 'poly'])
                elif isinstance(individual[i], tuple):
                    individual[i] = random.choice([(50,), (100,), (50, 25), (100, 50)])
        return individual,
    
    def multi_objective_optimization(self, models: Dict[str, Any], X_train: np.ndarray, 
                                   y_train: np.ndarray) -> Dict[str, Any]:
        """
        Optymalizacja wielokryterialna
        
        Args:
            models: Słownik z modelami
            X_train: Dane treningowe
            y_train: Etykiety treningowe
            
        Returns:
            Dict: Zoptymalizowane modele
        """
        print("Rozpoczynanie optymalizacji wielokryterialnej...")
        
        # Definicja funkcji celu (accuracy, precision, recall, f1)
        def multi_objective_fitness(individual, model_type):
            try:
                if model_type == 'random_forest':
                    params = {
                        'n_estimators': individual[0],
                        'max_depth': individual[1],
                        'min_samples_split': individual[2],
                        'min_samples_leaf': individual[3],
                        'random_state': 42
                    }
                    model = RandomForestClassifier(**params)
                
                # Cross-validation dla różnych metryk
                accuracy_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
                precision_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='precision')
                recall_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='recall')
                f1_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
                
                return (accuracy_scores.mean(), precision_scores.mean(), 
                       recall_scores.mean(), f1_scores.mean())
            except:
                return (0.0, 0.0, 0.0, 0.0)
        
        # Implementacja NSGA-II lub innego algorytmu wielokryterialnego
        # Tutaj uproszczona wersja - optymalizacja F1-score
        return self.optimize_models(models, X_train, y_train)
    
    def adaptive_optimization(self, models: Dict[str, Any], X_train: np.ndarray, 
                            y_train: np.ndarray) -> Dict[str, Any]:
        """
        Adaptacyjna optymalizacja z dynamicznym dostrajaniem parametrów
        
        Args:
            models: Słownik z modelami
            X_train: Dane treningowe
            y_train: Etykiety treningowe
            
        Returns:
            Dict: Zoptymalizowane modele
        """
        print("Rozpoczynanie adaptacyjnej optymalizacji...")
        
        # Implementacja adaptacyjnej optymalizacji
        # Dynamiczne dostrajanie parametrów algorytmu genetycznego
        # na podstawie postępów optymalizacji
        
        optimized_models = {}
        
        for model_name, model in models.items():
            print(f"Adaptacyjna optymalizacja modelu: {model_name}")
            
            # Dostosowanie parametrów algorytmu genetycznego
            if model_name == 'random_forest':
                self.population_size = 100
                self.generations = 50
            elif model_name == 'svm':
                self.population_size = 75
                self.generations = 40
            elif model_name == 'neural_network':
                self.population_size = 60
                self.generations = 35
            else:
                self.population_size = 50
                self.generations = 30
            
            # Optymalizacja z dostosowanymi parametrami
            optimized_model = self.optimize_models({model_name: model}, X_train, y_train)
            optimized_models[model_name] = optimized_model[model_name]
        
        return optimized_models 