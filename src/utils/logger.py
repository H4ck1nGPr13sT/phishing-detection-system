"""
Moduł do logowania zdarzeń w systemie wykrywania phishing
"""

import logging
import os
from datetime import datetime

def setup_logger(name='phishing_detection', level=logging.INFO):
    """
    Konfiguracja loggera
    
    Args:
        name (str): Nazwa loggera
        level: Poziom logowania
    
    Returns:
        logging.Logger: Skonfigurowany logger
    """
    
    # Tworzenie katalogu logs jeśli nie istnieje
    os.makedirs('logs', exist_ok=True)
    
    # Konfiguracja loggera
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Usunięcie istniejących handlerów
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Handler do pliku
    log_filename = f"logs/phishing_detection_{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = logging.FileHandler(log_filename, encoding='utf-8')
    file_handler.setLevel(level)
    
    # Handler do konsoli
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    
    # Format logów
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Dodanie handlerów
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger 