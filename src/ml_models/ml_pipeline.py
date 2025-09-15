"""
Pipeline uczenia maszynowego dla wykrywania phishing
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os
from typing import Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

class MLPipeline:
    """Pipeline uczenia maszynowego"""
    
    def __init__(self):
        self.models = {}
        self.best_models = {}
        self.model_scores = {}
        
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """
        Trenowanie wszystkich modeli
        
        Args:
            X_train: Dane treningowe
            y_train: Etykiety treningowe
            
        Returns:
            Dict: Słownik z wytrenowanymi modelami
        """
        print("Rozpoczynanie trenowania modeli ML...")
        
        # 1. Random Forest
        print("Trenowanie Random Forest...")
        rf_model = self._train_random_forest(X_train, y_train)
        self.models['random_forest'] = rf_model
        
        # 2. Support Vector Machine
        print("Trenowanie SVM...")
        svm_model = self._train_svm(X_train, y_train)
        self.models['svm'] = svm_model
        
        # 3. Neural Network
        print("Trenowanie Neural Network...")
        nn_model = self._train_neural_network(X_train, y_train)
        self.models['neural_network'] = nn_model
        
        # 4. Gradient Boosting
        print("Trenowanie Gradient Boosting...")
        gb_model = self._train_gradient_boosting(X_train, y_train)
        self.models['gradient_boosting'] = gb_model
        
        # 5. Logistic Regression
        print("Trenowanie Logistic Regression...")
        lr_model = self._train_logistic_regression(X_train, y_train)
        self.models['logistic_regression'] = lr_model
        
        # 6. Naive Bayes
        print("Trenowanie Naive Bayes...")
        nb_model = self._train_naive_bayes(X_train, y_train)
        self.models['naive_bayes'] = nb_model
        
        # 7. Decision Tree
        print("Trenowanie Decision Tree...")
        dt_model = self._train_decision_tree(X_train, y_train)
        self.models['decision_tree'] = dt_model
        
        print("Trenowanie modeli ML zakończone!")
        return self.models
    
    def _train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
        """Trenowanie Random Forest"""
        # Parametry do optymalizacji
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'random_state': [42]
        }
        
        rf = RandomForestClassifier()
        grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='f1', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        print(f"Random Forest - najlepsze parametry: {grid_search.best_params_}")
        print(f"Random Forest - najlepszy score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def _train_svm(self, X_train: np.ndarray, y_train: np.ndarray) -> SVC:
        """Trenowanie Support Vector Machine"""
        # Parametry do optymalizacji
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
            'random_state': [42]
        }
        
        svm = SVC(probability=True)
        grid_search = GridSearchCV(svm, param_grid, cv=5, scoring='f1', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        print(f"SVM - najlepsze parametry: {grid_search.best_params_}")
        print(f"SVM - najlepszy score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def _train_neural_network(self, X_train: np.ndarray, y_train: np.ndarray) -> MLPClassifier:
        """Trenowanie Neural Network"""
        # Parametry do optymalizacji
        param_grid = {
            'hidden_layer_sizes': [(50,), (100,), (50, 25), (100, 50)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate': ['constant', 'adaptive'],
            'max_iter': [500],
            'random_state': [42]
        }
        
        nn = MLPClassifier()
        grid_search = GridSearchCV(nn, param_grid, cv=5, scoring='f1', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        print(f"Neural Network - najlepsze parametry: {grid_search.best_params_}")
        print(f"Neural Network - najlepszy score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def _train_gradient_boosting(self, X_train: np.ndarray, y_train: np.ndarray) -> GradientBoostingClassifier:
        """Trenowanie Gradient Boosting"""
        # Parametry do optymalizacji
        param_grid = {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'random_state': [42]
        }
        
        gb = GradientBoostingClassifier()
        grid_search = GridSearchCV(gb, param_grid, cv=5, scoring='f1', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        print(f"Gradient Boosting - najlepsze parametry: {grid_search.best_params_}")
        print(f"Gradient Boosting - najlepszy score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def _train_logistic_regression(self, X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
        """Trenowanie Logistic Regression"""
        # Parametry do optymalizacji
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga'],
            'random_state': [42]
        }
        
        lr = LogisticRegression()
        grid_search = GridSearchCV(lr, param_grid, cv=5, scoring='f1', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        print(f"Logistic Regression - najlepsze parametry: {grid_search.best_params_}")
        print(f"Logistic Regression - najlepszy score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def _train_naive_bayes(self, X_train: np.ndarray, y_train: np.ndarray) -> GaussianNB:
        """Trenowanie Naive Bayes"""
        nb = GaussianNB()
        nb.fit(X_train, y_train)
        
        # Cross-validation score
        cv_scores = cross_val_score(nb, X_train, y_train, cv=5, scoring='f1')
        print(f"Naive Bayes - średni CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        return nb
    
    def _train_decision_tree(self, X_train: np.ndarray, y_train: np.ndarray) -> DecisionTreeClassifier:
        """Trenowanie Decision Tree"""
        # Parametry do optymalizacji
        param_grid = {
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'criterion': ['gini', 'entropy'],
            'random_state': [42]
        }
        
        dt = DecisionTreeClassifier()
        grid_search = GridSearchCV(dt, param_grid, cv=5, scoring='f1', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        print(f"Decision Tree - najlepsze parametry: {grid_search.best_params_}")
        print(f"Decision Tree - najlepszy score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def evaluate_models(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Dict]:
        """
        Ewaluacja wszystkich modeli
        
        Args:
            X_test: Dane testowe
            y_test: Etykiety testowe
            
        Returns:
            Dict: Wyniki ewaluacji
        """
        results = {}
        
        for name, model in self.models.items():
            print(f"\nEwaluacja modelu: {name}")
            
            # Predykcje
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Metryki
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
            
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'y_pred': y_pred,
                'y_proba': y_proba
            }
            
            # AUC jeśli dostępne prawdopodobieństwa
            if y_proba is not None:
                auc = roc_auc_score(y_test, y_proba)
                results[name]['auc'] = auc
            
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            if 'auc' in results[name]:
                print(f"  AUC: {results[name]['auc']:.4f}")
        
        return results
    
    def get_best_model(self, metric: str = 'f1') -> Tuple[str, Any]:
        """
        Zwraca najlepszy model według wybranej metryki
        
        Args:
            metric: Metryka do porównania ('accuracy', 'precision', 'recall', 'f1', 'auc')
            
        Returns:
            Tuple: (nazwa modelu, model)
        """
        if not self.models:
            raise ValueError("Brak wytrenowanych modeli")
        
        # Ewaluacja jeśli nie została wykonana
        if not hasattr(self, 'evaluation_results'):
            print("Wykonanie ewaluacji modeli...")
            # Tutaj potrzebujemy X_test i y_test - zwracamy pierwszy model
            return list(self.models.items())[0]
        
        # Znalezienie najlepszego modelu
        best_model_name = max(self.evaluation_results.keys(), 
                             key=lambda x: self.evaluation_results[x].get(metric, 0))
        
        return best_model_name, self.models[best_model_name]
    
    def save_models(self, save_path: str = "models/"):
        """Zapisywanie modeli"""
        os.makedirs(save_path, exist_ok=True)
        
        for name, model in self.models.items():
            model_path = os.path.join(save_path, f"{name}_model.pkl")
            joblib.dump(model, model_path)
            print(f"Model {name} zapisany w: {model_path}")
    
    def load_models(self, load_path: str = "models/") -> Dict[str, Any]:
        """Ładowanie modeli"""
        loaded_models = {}
        
        model_files = [
            'random_forest_model.pkl', 'svm_model.pkl', 'neural_network_model.pkl',
            'gradient_boosting_model.pkl', 'logistic_regression_model.pkl',
            'naive_bayes_model.pkl', 'decision_tree_model.pkl'
        ]
        
        for model_file in model_files:
            model_path = os.path.join(load_path, model_file)
            if os.path.exists(model_path):
                model_name = model_file.replace('_model.pkl', '')
                loaded_models[model_name] = joblib.load(model_path)
                print(f"Model {model_name} załadowany z: {model_path}")
        
        self.models = loaded_models
        return loaded_models
    
    def ensemble_predict(self, X: np.ndarray, method: str = 'voting') -> np.ndarray:
        """
        Predykcja ensemble
        
        Args:
            X: Dane do predykcji
            method: Metoda ensemble ('voting', 'averaging')
            
        Returns:
            np.ndarray: Predykcje
        """
        if not self.models:
            raise ValueError("Brak wytrenowanych modeli")
        
        if method == 'voting':
            # Głosowanie większościowe
            predictions = []
            for model in self.models.values():
                pred = model.predict(X)
                predictions.append(pred)
            
            # Głosowanie większościowe
            ensemble_pred = np.mean(predictions, axis=0)
            return (ensemble_pred > 0.5).astype(int)
        
        elif method == 'averaging':
            # Średnia prawdopodobieństw
            probabilities = []
            for model in self.models.values():
                if hasattr(model, 'predict_proba'):
                    prob = model.predict_proba(X)[:, 1]
                    probabilities.append(prob)
                else:
                    # Jeśli model nie ma predict_proba, używamy predict
                    pred = model.predict(X)
                    probabilities.append(pred)
            
            avg_prob = np.mean(probabilities, axis=0)
            return (avg_prob > 0.5).astype(int)
        
        else:
            raise ValueError(f"Nieobsługiwana metoda ensemble: {method}")
    
    def get_feature_importance(self, model_name: str = None) -> Dict[str, float]:
        """
        Zwraca ważność cech dla modelu
        
        Args:
            model_name: Nazwa modelu (jeśli None, zwraca dla najlepszego)
            
        Returns:
            Dict: Słownik z ważnością cech
        """
        if model_name is None:
            model_name, _ = self.get_best_model()
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            return dict(zip(range(len(model.feature_importances_)), model.feature_importances_))
        elif hasattr(model, 'coef_'):
            return dict(zip(range(len(model.coef_[0])), abs(model.coef_[0])))
        else:
            raise ValueError(f"Model {model_name} nie ma atrybutu feature_importances_ ani coef_") 