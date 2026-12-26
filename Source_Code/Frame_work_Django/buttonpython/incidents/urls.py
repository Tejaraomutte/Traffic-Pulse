from django.urls import path

from .api_views import (
    ClassifyTextView,
    HealthView,
    TrafficMapView,
    TrafficPostListView,
    TrafficSummaryView,
)

urlpatterns = [
    path('health/', HealthView.as_view(), name='api-health'),
    path('incidents/', TrafficPostListView.as_view(), name='incident-list'),
    path('incidents/summary/', TrafficSummaryView.as_view(), name='incident-summary'),
    path('incidents/map/', TrafficMapView.as_view(), name='incident-map'),
    path('classify/', ClassifyTextView.as_view(), name='classify-text'),
]
