from rest_framework import serializers

from .models import TrafficPost


class TrafficPostSerializer(serializers.ModelSerializer):
    class Meta:
        model = TrafficPost
        fields = (
            'id',
            'source_type',
            'source_id',
            'text',
            'traffic_label',
            'label_source',
            'incident_type',
            'sentiment',
            'severity',
            'location_text',
            'latitude',
            'longitude',
            'occurred_at',
            'created_at',
        )
        read_only_fields = fields


class ClassifyTextSerializer(serializers.Serializer):
    text = serializers.CharField(
        max_length=10000,
        allow_blank=False,
        trim_whitespace=True,
    )
