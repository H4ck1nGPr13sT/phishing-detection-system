"""
Aplikacja webowa Dash do wykrywania phishing
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import plotly.graph_objs as go
import plotly.express as px
import numpy as np
import pandas as pd
import joblib
import os
from typing import Dict, Any, List
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.feature_extractor import FeatureExtractor
from ml_models.ml_pipeline import MLPipeline
from rule_based.rule_system import RuleBasedSystem
from probabilistic.bayesian_system import BayesianSystem

def create_app():
    """Tworzenie aplikacji Dash"""
    
    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.BOOTSTRAP],
        title="System Wykrywania Phishing",
        suppress_callback_exceptions=True
    )
    
    # Layout aplikacji
    app.layout = dbc.Container([
        # Nagłówek
        dbc.Row([
            dbc.Col([
                html.H1("🛡️ System Wykrywania Ataków Phishing", 
                       className="text-center text-primary mb-4"),
                html.Hr()
            ])
        ]),
        
        # Główny panel
        dbc.Row([
            # Panel lewy - wprowadzanie tekstu
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([
                        html.H4("📝 Analiza Tekstu", className="mb-0")
                    ]),
                    dbc.CardBody([
                        dbc.Textarea(
                            id="text-input",
                            placeholder="Wprowadź tekst do analizy...",
                            rows=5,
                            className="mb-3"
                        ),
                        dbc.Button(
                            "🔍 Analizuj",
                            id="analyze-button",
                            color="primary",
                            size="lg",
                            className="w-100"
                        )
                    ])
                ], className="mb-4"),
                
                # Przykłady
                dbc.Card([
                    dbc.CardHeader([
                        html.H5("📋 Przykłady", className="mb-0")
                    ]),
                    dbc.CardBody([
                        dbc.Button(
                            "Przykład phishing",
                            id="phishing-example",
                            color="danger",
                            size="sm",
                            className="me-2 mb-2"
                        ),
                        dbc.Button(
                            "Przykład bezpieczny",
                            id="safe-example",
                            color="success",
                            size="sm",
                            className="mb-2"
                        )
                    ])
                ])
            ], md=4),
            
            # Panel prawy - wyniki
            dbc.Col([
                # Wyniki ogólne
                dbc.Card([
                    dbc.CardHeader([
                        html.H4("📊 Wyniki Analizy", className="mb-0")
                    ]),
                    dbc.CardBody([
                        html.Div(id="results-container")
                    ])
                ], className="mb-4"),
                
                # Wykresy
                dbc.Card([
                    dbc.CardHeader([
                        html.H4("📈 Wykresy", className="mb-0")
                    ]),
                    dbc.CardBody([
                        dcc.Graph(id="results-chart"),
                        dcc.Graph(id="confidence-chart")
                    ])
                ])
            ], md=8)
        ]),
        
        # Panel szczegółów
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([
                        html.H4("🔍 Szczegółowa Analiza", className="mb-0")
                    ]),
                    dbc.CardBody([
                        html.Div(id="detailed-analysis")
                    ])
                ])
            ])
        ], className="mt-4"),
        
        # Footer
        dbc.Row([
            dbc.Col([
                html.Hr(),
                html.P(
                    "System stworzony w ramach pracy inżynierskiej | "
                    "Wykorzystuje uczenie maszynowe, algorytmy ewolucyjne, "
                    "system regułowy i probabilistyczny",
                    className="text-center text-muted"
                )
            ])
        ])
    ], fluid=True)
    
    # Callback do analizy tekstu
    @app.callback(
        [Output("results-container", "children"),
         Output("results-chart", "figure"),
         Output("confidence-chart", "figure"),
         Output("detailed-analysis", "children")],
        [Input("analyze-button", "n_clicks"),
         Input("phishing-example", "n_clicks"),
         Input("safe-example", "n_clicks")],
        [State("text-input", "value")]
    )
    def analyze_text(analyze_clicks, phishing_clicks, safe_clicks, text):
        """Analiza wprowadzonego tekstu"""
        
        # Sprawdzenie który przycisk został kliknięty
        ctx = callback_context
        if not ctx.triggered:
            return [], {}, {}, []
        
        button_id = ctx.triggered[0]['prop_id'].split('.')[0]
        
        # Ustawienie przykładowego tekstu
        if button_id == "phishing-example":
            text = ("URGENT: Your account has been suspended! "
                   "Click here to verify immediately: http://bit.ly/fake-bank")
        elif button_id == "safe-example":
            text = ("Meeting scheduled for tomorrow at 2 PM in conference room A. "
                   "Please bring your quarterly report.")
        
        if not text or not analyze_clicks:
            return [], {}, {}, []
        
        try:
            # Analiza tekstu
            results = perform_analysis(text)
            
            # Wyniki ogólne
            results_container = create_results_container(results)
            
            # Wykres wyników
            results_chart = create_results_chart(results)
            
            # Wykres pewności
            confidence_chart = create_confidence_chart(results)
            
            # Szczegółowa analiza
            detailed_analysis = create_detailed_analysis(text, results)
            
            return results_container, results_chart, confidence_chart, detailed_analysis
            
        except Exception as e:
            return [
                dbc.Alert(f"Błąd podczas analizy: {str(e)}", color="danger")
            ], {}, {}, []
    
    return app

def perform_analysis(text: str) -> Dict[str, Any]:
    """Wykonanie analizy tekstu"""
    
    print(f"DEBUG: Analyzing text: {text[:100]}...")
    
    # Ekstrakcja cech
    feature_extractor = FeatureExtractor()
    features = feature_extractor.extract_features([text])
    
    # Convert to dense array if it's sparse
    if hasattr(features, 'toarray'):
        features = features.toarray()
    
    print(f"DEBUG: Features extracted: {features.shape}")
    
    # Ładowanie modeli (jeśli istnieją)
    results = {
        'text': text,
        'features': features[0],
        'methods': {}
    }
    
    # Analiza systemem regułowym
    try:
        rule_system = RuleBasedSystem()
        print("DEBUG: Rule system created")
        
        # Calculate score directly
        score = rule_system._calculate_score(text)
        print(f"DEBUG: Rule system score: {score}")
        
        rule_pred = 1 if score > rule_system.threshold else 0
        rule_conf = score
        
        results['methods']['rule_based'] = {
            'prediction': int(rule_pred),
            'confidence': float(rule_conf),
            'score': float(score)
        }
        print(f"DEBUG: Rule-based result: {results['methods']['rule_based']}")
    except Exception as e:
        print(f"DEBUG: Rule system error: {str(e)}")
        results['methods']['rule_based'] = {
            'prediction': 0,
            'confidence': 0.5,
            'score': 0.0
        }
    
    # Analiza systemem bayesowskim
    try:
        bayesian_system = BayesianSystem()
        print("DEBUG: Bayesian system created")
        
        # Ensure features are dense
        dense_features = features.toarray() if hasattr(features, 'toarray') else features
        
        bayes_pred, bayes_prob = bayesian_system.predict(dense_features)
        results['methods']['bayesian'] = {
            'prediction': int(bayes_pred[0]),
            'confidence': float(bayes_prob[0]),
            'probability': float(bayes_prob[0])
        }
        print(f"DEBUG: Bayesian result: {results['methods']['bayesian']}")
    except Exception as e:
        print(f"DEBUG: Bayesian system error: {str(e)}")
        results['methods']['bayesian'] = {
            'prediction': 0,
            'confidence': 0.5,
            'probability': 0.5
        }
    
    # Analiza modelami ML (jeśli dostępne)
    ml_models_path = "models/"
    if os.path.exists(ml_models_path):
        print(f"DEBUG: ML models path exists: {ml_models_path}")
        try:
            ml_pipeline = MLPipeline()
            loaded_models = ml_pipeline.load_models(ml_models_path)
            
            # Ensure features are dense for ML models
            dense_features = features.toarray() if hasattr(features, 'toarray') else features
            
            for name, model in loaded_models.items():
                try:
                    pred = model.predict(dense_features)[0]
                    prob = model.predict_proba(dense_features)[0][1] if hasattr(model, 'predict_proba') else 0.5
                    
                    results['methods'][name] = {
                        'prediction': int(pred),
                        'confidence': float(prob),
                        'probability': float(prob)
                    }
                    print(f"DEBUG: {name} result: {results['methods'][name]}")
                except Exception as e:
                    print(f"DEBUG: {name} error: {str(e)}")
                    results['methods'][name] = {
                        'prediction': 0,
                        'confidence': 0.5,
                        'probability': 0.5
                    }
        except Exception as e:
            print(f"DEBUG: ML pipeline error: {str(e)}")
    else:
        print(f"DEBUG: ML models path does not exist: {ml_models_path}")
    
    # Obliczenie wyniku końcowego
    predictions = [method['prediction'] for method in results['methods'].values()]
    confidences = [method['confidence'] for method in results['methods'].values()]
    
    results['final_prediction'] = 1 if np.mean(predictions) > 0.5 else 0
    results['final_confidence'] = np.mean(confidences)
    results['agreement'] = np.std(predictions)  # Niższa wartość = większa zgodność
    
    print(f"DEBUG: Final result - prediction: {results['final_prediction']}, confidence: {results['final_confidence']}")
    
    return results

def create_results_container(results: Dict[str, Any]) -> List:
    """Tworzenie kontenera z wynikami"""
    
    # Status ogólny
    status = "🟢 BEZPIECZNY" if results['final_prediction'] == 0 else "🔴 PHISHING"
    status_color = "success" if results['final_prediction'] == 0 else "danger"
    
    # Zgodność modeli
    agreement_text = "Wysoka" if results['agreement'] < 0.3 else "Średnia" if results['agreement'] < 0.6 else "Niska"
    agreement_color = "success" if results['agreement'] < 0.3 else "warning" if results['agreement'] < 0.6 else "danger"
    
    return [
        # Status ogólny
        dbc.Alert([
            html.H3(status, className="mb-0"),
            html.P(f"Pewność: {results['final_confidence']:.1%}", className="mb-0")
        ], color=status_color, className="mb-3"),
        
        # Zgodność modeli
        dbc.Alert([
            html.H5("Zgodność modeli:", className="mb-1"),
            html.P(f"{agreement_text} ({results['agreement']:.2f})", className="mb-0")
        ], color=agreement_color, className="mb-3"),
        
        # Wyniki poszczególnych metod
        html.H5("Wyniki poszczególnych metod:"),
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H6(method_name.replace('_', ' ').title()),
                        html.P(
                            f"{'🔴 PHISHING' if method_data['prediction'] == 1 else '🟢 BEZPIECZNY'}",
                            className="mb-1"
                        ),
                        html.Small(f"Pewność: {method_data['confidence']:.1%}")
                    ])
                ])
            ], md=3) for method_name, method_data in results['methods'].items()
        ])
    ]

def create_results_chart(results: Dict[str, Any]) -> go.Figure:
    """Tworzenie wykresu wyników"""
    
    methods = list(results['methods'].keys())
    predictions = [results['methods'][method]['prediction'] for method in methods]
    confidences = [results['methods'][method]['confidence'] for method in methods]
    
    fig = go.Figure()
    
    # Wykres słupkowy
    fig.add_trace(go.Bar(
        x=methods,
        y=confidences,
        marker_color=['red' if pred == 1 else 'green' for pred in predictions],
        name='Pewność',
        text=[f"{conf:.1%}" for conf in confidences],
        textposition='auto'
    ))
    
    fig.update_layout(
        title="Wyniki poszczególnych metod",
        xaxis_title="Metoda",
        yaxis_title="Pewność",
        yaxis=dict(range=[0, 1]),
        showlegend=False
    )
    
    return fig

def create_confidence_chart(results: Dict[str, Any]) -> go.Figure:
    """Tworzenie wykresu pewności"""
    
    methods = list(results['methods'].keys())
    confidences = [results['methods'][method]['confidence'] for method in methods]
    
    fig = go.Figure(data=[
        go.Scatterpolar(
            r=confidences,
            theta=methods,
            fill='toself',
            name='Pewność'
        )
    ])
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )),
        showlegend=False,
        title="Radar chart - Pewność metod"
    )
    
    return fig

def create_detailed_analysis(text: str, results: Dict[str, Any]) -> List:
    """Tworzenie szczegółowej analizy"""
    
    # Analiza regułowa
    rule_explanations = []
    if 'rule_based' in results['methods']:
        try:
            rule_system = RuleBasedSystem()
            explanations = rule_system.get_rule_explanations(text)
            
            rule_explanations = [
                html.H5("Analiza regułowa:"),
                dbc.Table([
                    html.Thead([
                        html.Tr([
                            html.Th("Reguła"),
                            html.Th("Wynik"),
                            html.Th("Waga"),
                            html.Th("Opis")
                        ])
                    ]),
                    html.Tbody([
                        html.Tr([
                            html.Td(rule_name.replace('_', ' ').title()),
                            html.Td(f"{details['score']:.3f}"),
                            html.Td(f"{details['weight']:.3f}"),
                            html.Td(details['description'])
                        ]) for rule_name, details in explanations.items()
                    ])
                ], bordered=True, hover=True)
            ]
        except:
            rule_explanations = [html.P("Analiza regułowa niedostępna")]
    
    # Analiza cech
    feature_names = [
        'Długość tekstu', 'Słowa kluczowe', 'URL-e', 'Język pilności',
        'Manipulacja emocjonalna', 'Błędy gramatyczne', 'Formatowanie',
        'Niezgodność domen', 'Sentyment'
    ]
    
    features_analysis = [
        html.H5("Analiza cech:"),
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H6(feature_name),
                        html.P(f"{value:.3f}")
                    ])
                ])
            ], md=4) for feature_name, value in zip(feature_names, results['features'][:9])
        ])
    ]
    
    return rule_explanations + features_analysis

if __name__ == "__main__":
    app = create_app()
    app.run_server(debug=True, host='0.0.0.0', port=5000) 
