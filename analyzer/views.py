# analyzer/views.py
from django.shortcuts import render, redirect
from .services import RequirementExtractor
import pandas as pd
import json

try:
    extractor = RequirementExtractor()
except Exception as e:
    extractor = None

def upload_page(request):
    if request.method == 'POST':
        reviews_file = request.FILES.get('reviews_file')
        benchmark_file = request.FILES.get('benchmark_file')
        
        reviews = load_reviews_from_file(reviews_file)
        request.session['reviews'] = reviews
        
        if benchmark_file:
            benchmark_df = pd.read_excel(benchmark_file)
            request.session['benchmark_data'] = benchmark_df.to_json()
        elif 'benchmark_data' in request.session:
             del request.session['benchmark_data']
             
        return redirect('analysis_page')
        
    return render(request, 'analyzer/upload_page.html')

def load_reviews_from_file(uploaded_file):
    reviews = []
    if uploaded_file:
        try:
            if uploaded_file.name.endswith('.txt'):
                content = uploaded_file.read().decode('utf-8')
                reviews.extend(content.strip().split('\n'))
            elif uploaded_file.name.endswith('.xlsx'):
                df = pd.read_excel(uploaded_file)
                if not df.empty: reviews.extend(df.iloc[:, 0].astype(str).tolist())
        except Exception as e:
            print(f"Error reading file {uploaded_file.name}: {e}")
    return [r.strip() for r in reviews if r.strip()]

def analysis_page(request):
    # This view is now corrected and no longer has the AttributeError
    reviews = request.session.get('reviews', [])
    context = {'reviews_submitted': '\n'.join(reviews)}
    
    if request.method == 'POST' and extractor and reviews:
        action = request.POST.get('action')
        if action == 'extract_keywords': context['step1_results'] = extractor.step1_extract_features(reviews)
        elif action == 'analyze_sentiment': context['step2_results'] = extractor.step2_analyze_sentiment(reviews)
        elif action == 'classify': context['step3_results'] = extractor.step3_classify_requirements(reviews)
        elif action == 'prioritize': context['step4_results'] = extractor.step4_prioritize_requirements(reviews)
            
    return render(request, 'analyzer/analysis_page.html', context)

def ablation_page(request):
    reviews = request.session.get('reviews', [])
    context = {}
    if request.method == 'POST' and reviews and extractor:
        # CORRECTED: No longer needs ground_truth_labels
        ablation_data = extractor.run_ablation_study_on_data(reviews) 
        context['ablation_data'] = ablation_data
        context['ablation_labels'] = json.dumps([item['config'] for item in ablation_data])
        context['ablation_f1'] = json.dumps([float(item['f1_score']) for item in ablation_data])
    elif request.method == 'POST':
        context['error'] = "No review data found. Please upload a file on the 'Upload Data' page first."
    return render(request, 'analyzer/ablation_study.html', context)

def performance_page(request):
    reviews = request.session.get('reviews', [])
    context = {}
    if request.method == 'POST' and reviews and extractor:
        performance_data = extractor.run_baselines_on_data(reviews)
        metrics = ['Precision', 'F1_Score'] # CORRECTED KEY
        table_data = []
        for metric in metrics:
            row = {'metric': metric}
            for model_name, model_metrics in performance_data.items():
                row[model_name] = f"{model_metrics[metric]:.2f}"
            table_data.append(row)
        context['table_data'] = table_data
        context['perf_labels'] = json.dumps(list(performance_data.keys()))
        # CORRECTED KEY from 'F1-Score' to 'F1_Score'
        context['perf_f1'] = json.dumps([d['F1_Score'] for d in performance_data.values()])
    elif request.method == 'POST':
        context['error'] = "No review data found. Please upload a file on the main page first."
    return render(request, 'analyzer/performance_metrics.html', context)

def confusion_page(request):
    benchmark_json = request.session.get('benchmark_data')
    context = {}
    if extractor and benchmark_json:
        benchmark_df = pd.read_json(benchmark_json)
        confusion_data = extractor.generate_confusion_matrix_on_data(benchmark_df)
        context['confusion_data'] = confusion_data
    else:
        context['error'] = "No benchmark file found in the current session. Please upload a benchmark file to generate this report."
    return render(request, 'analyzer/confusion_matrix.html', context)

def welcome_page(request):
    return render(request, 'analyzer/welcome_page.html')