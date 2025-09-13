# analyzer/urls.py
from django.urls import path
from . import views

urlpatterns = [
    # La racine du site ('/') pointe maintenant vers la nouvelle page d'accueil
    path('', views.welcome_page, name='welcome_page'),
    
    # La page d'upload a maintenant sa propre URL
    path('upload/', views.upload_page, name='upload_page'),
    
    # Les autres pages conservent leurs URLs
    path('analysis/', views.analysis_page, name='analysis_page'),
    path('ablation-study/', views.ablation_page, name='ablation_page'),
    path('confusion-matrix/', views.confusion_page, name='confusion_page'),
    path('performance-metrics/', views.performance_page, name='performance_page'),
]