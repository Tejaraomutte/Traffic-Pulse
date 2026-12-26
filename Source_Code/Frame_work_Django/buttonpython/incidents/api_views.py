from django.db.models import Count, Q
from rest_framework import generics, status
from rest_framework.exceptions import ValidationError
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from .models import TrafficPost
from .serializers import ClassifyTextSerializer, TrafficPostSerializer
from .services.classifier import (
    ClassifierUnavailable,
    classify_text,
    classifier_model_available,
)


class HealthView(APIView):
    def get(self, request):
        return Response({
            'status': 'ok',
            'classifier_ready': classifier_model_available(),
        })


class TrafficPostListView(generics.ListAPIView):
    serializer_class = TrafficPostSerializer

    def get_queryset(self):
        posts = TrafficPost.objects.all()

        traffic = self.request.query_params.get('traffic')
        if traffic not in (None, '', 'all'):
            if traffic not in ('true', 'false'):
                raise ValidationError({
                    'traffic': 'Use true, false, or all.'
                })
            posts = posts.filter(traffic_label=(traffic == 'true'))

        search = self.request.query_params.get('search', '').strip()
        if search:
            if len(search) > 200:
                raise ValidationError({
                    'search': 'Search text must be 200 characters or fewer.'
                })
            posts = posts.filter(
                Q(text__icontains=search)
                | Q(location_text__icontains=search)
                | Q(source_id__icontains=search)
            )

        return posts


class TrafficSummaryView(APIView):
    def get(self, request):
        summary = TrafficPost.objects.aggregate(
            total_posts=Count('pk'),
            traffic_posts=Count('pk', filter=Q(traffic_label=True)),
            non_traffic_posts=Count('pk', filter=Q(traffic_label=False)),
            unlabeled_posts=Count('pk', filter=Q(traffic_label__isnull=True)),
            geocoded_posts=Count(
                'pk',
                filter=Q(latitude__isnull=False, longitude__isnull=False),
            ),
            timed_posts=Count('pk', filter=Q(occurred_at__isnull=False)),
        )
        return Response(summary)


class TrafficMapView(generics.ListAPIView):
    serializer_class = TrafficPostSerializer

    def get_queryset(self):
        return TrafficPost.objects.filter(
            latitude__isnull=False,
            longitude__isnull=False,
        )


class ClassifyTextView(APIView):
    throttle_classes = (ScopedRateThrottle,)
    throttle_scope = 'classification'

    def post(self, request):
        serializer = ClassifyTextSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        try:
            result = classify_text(serializer.validated_data['text'])
        except ClassifierUnavailable as exc:
            return Response(
                {'detail': str(exc)},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        return Response(result)
