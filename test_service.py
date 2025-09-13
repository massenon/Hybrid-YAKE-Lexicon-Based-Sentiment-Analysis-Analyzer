# test_service.py

# This script allows you to test the backend logic directly.
from analyzer.services import RequirementExtractor
import pandas as pd
import time

# Ensure Pandas displays all columns for clear output
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)

# Sample reviews in multiple languages to test the full pipeline
sample_reviews = [
    # English
    "The app is great for logging my blood sugar readings, but the data sync is always failing. It never connects, it's making the app crash.",
    "I love this app! The step counter is very accurate. It would be perfect if it had a dark mode for the user interface.",
    "The pill reminder is a lifesaver! It has never failed me. However, the UI is a bit confusing and hard to navigate.",
    "Concerns about data privacy and how my information is stored. The app needs better security features.",
    
    # Spanish
    "La aplicación es fantástica para el seguimiento de la glucosa, pero la sincronización de datos siempre falla.",
    "Me encanta el contador de pasos, es muy preciso. Sería genial una interfaz de usuario con modo oscuro.",

    # French
    "Le rappel de pilules est une fonctionnalité incroyable. Dommage que l'interface utilisateur soit si confuse.",
    "L'application se bloque tout le temps, surtout pendant la synchronisation des données. C'est très frustrant.",

    # German
    "Der Schrittzähler funktioniert einwandfrei, aber der Akkuverbrauch ist zu hoch. Das stört die Performance.",
    "Ich habe Bedenken hinsichtlich des Datenschutzes und der Datensicherheit."
]

if __name__ == "__main__":
    print("--- Initializing Requirement Extractor ---")
    start_time = time.time()
    
    # Initialize the service - make sure the path to your model is correct
    extractor = RequirementExtractor(model_path='models/GoogleNews-vectors-negative300.bin.gz')
    
    load_time = time.time() - start_time
    print(f"--- Model loaded in {load_time:.2f} seconds ---")
    
    if extractor.word_vectors:
        print("\n--- Starting Analysis on Sample Reviews ---")
        analysis_start_time = time.time()
        
        results_df = extractor.extract_and_classify(sample_reviews)
        
        analysis_time = time.time() - analysis_start_time
        
        print("\n--- Prioritized Requirements ---")
        print(results_df)
        print(f"\n--- Analysis completed in {analysis_time:.2f} seconds ---")
    else:
        print("\n--- Analysis skipped because model could not be loaded ---")