from django.contrib import admin

from .models import TrafficPost


@admin.register(TrafficPost)
class TrafficPostAdmin(admin.ModelAdmin):
    list_display = (
        'source_id',
        'source_type',
        'traffic_label',
        'incident_type',
        'severity',
        'sentiment',
        'occurred_at',
    )
    list_filter = (
        'source_type',
        'traffic_label',
        'incident_type',
        'severity',
        'sentiment',
    )
    search_fields = ('source_id', 'text', 'location_text')
    list_per_page = 50
