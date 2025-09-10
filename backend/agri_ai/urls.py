from django.urls import path
from . import views
from .views import PlantDiseasePredictView, SoilHealthAnalyzeView,get_weather_report



urlpatterns = [
    path('predict-plant-disease/', PlantDiseasePredictView.as_view(), name='predict-plant-disease'),
    path('soil-analysis/', SoilHealthAnalyzeView.as_view(), name='soil-analysis'), 
    path("weather-report/", get_weather_report, name="weather-report"),
    
   
]
