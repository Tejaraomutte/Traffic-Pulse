from django.db import models


class TrafficPost(models.Model):
    class SourceType(models.TextChoices):
        TRAINING_DATASET = 'training_dataset', 'Training dataset'
        X = 'x', 'X'
        MANUAL = 'manual', 'Manual'

    class IncidentType(models.TextChoices):
        ACCIDENT = 'accident', 'Accident'
        CONGESTION = 'congestion', 'Congestion'
        ROAD_BLOCKAGE = 'road_blockage', 'Road blockage'
        CONSTRUCTION = 'construction', 'Construction'
        VEHICLE_BREAKDOWN = 'vehicle_breakdown', 'Vehicle breakdown'

    class Sentiment(models.TextChoices):
        POSITIVE = 'positive', 'Positive'
        NEUTRAL = 'neutral', 'Neutral'
        NEGATIVE = 'negative', 'Negative'

    class Severity(models.TextChoices):
        LOW = 'low', 'Low'
        MEDIUM = 'medium', 'Medium'
        HIGH = 'high', 'High'

    class LabelSource(models.TextChoices):
        TRAINING_DATASET = 'training_dataset', 'Training dataset'
        HUMAN = 'human', 'Human reviewed'

    source_type = models.CharField(
        max_length=32,
        choices=SourceType.choices,
        default=SourceType.TRAINING_DATASET,
    )
    source_id = models.CharField(max_length=100, unique=True, null=True, blank=True)
    text = models.TextField()
    traffic_label = models.BooleanField(null=True, blank=True)
    label_source = models.CharField(
        max_length=32,
        choices=LabelSource.choices,
        null=True,
        blank=True,
    )
    incident_type = models.CharField(
        max_length=32,
        choices=IncidentType.choices,
        null=True,
        blank=True,
    )
    sentiment = models.CharField(
        max_length=16,
        choices=Sentiment.choices,
        null=True,
        blank=True,
    )
    severity = models.CharField(
        max_length=16,
        choices=Severity.choices,
        null=True,
        blank=True,
    )
    location_text = models.TextField(blank=True, default='')
    latitude = models.FloatField(null=True, blank=True)
    longitude = models.FloatField(null=True, blank=True)
    occurred_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ('-created_at', '-pk')
        indexes = [
            models.Index(
                fields=('source_type', 'traffic_label'),
                name='post_source_label_idx',
            ),
            models.Index(
                fields=('latitude', 'longitude'),
                name='post_coordinates_idx',
            ),
        ]

    def __str__(self):
        return self.source_id or f'Traffic post {self.pk}'
