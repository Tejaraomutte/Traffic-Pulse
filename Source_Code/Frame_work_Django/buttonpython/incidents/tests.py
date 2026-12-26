import csv
import tempfile
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from django.core.management import call_command, CommandError
from django.test import TestCase
from rest_framework.test import APITestCase

from .models import TrafficPost
from .services.classifier import ClassifierUnavailable


class ImportTrainingDataCommandTests(TestCase):
    def test_imports_binary_labels_and_skips_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / 'training.csv'
            with csv_path.open('w', encoding='utf-8', newline='') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(['1', 'post-1', 'Road blocked', 'Main Street'])
                writer.writerow(['1', 'post-1', 'Road blocked again', 'Main Street'])
                writer.writerow(['0', 'post-2', 'Quiet day', ''])
            output = StringIO()

            call_command(
                'import_training_data',
                csv_path=str(csv_path),
                stdout=output,
            )

        self.assertEqual(TrafficPost.objects.count(), 2)
        traffic_post = TrafficPost.objects.get(source_id='post-1')
        self.assertIs(traffic_post.traffic_label, True)
        self.assertIsNone(traffic_post.incident_type)
        self.assertIsNone(traffic_post.severity)
        self.assertIsNone(traffic_post.sentiment)
        self.assertIsNone(traffic_post.occurred_at)
        self.assertIn('skipped 1 duplicate IDs', output.getvalue())

    def test_conflicting_duplicate_labels_roll_back_the_import(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / 'training.csv'
            csv_path.write_text(
                '1,post-1,Traffic event,Main Street\n'
                '0,post-1,Non-traffic text,Main Street\n',
                encoding='utf-8',
            )

            with self.assertRaisesRegex(CommandError, 'conflicting labels'):
                call_command('import_training_data', csv_path=str(csv_path))

        self.assertEqual(TrafficPost.objects.count(), 0)


class TrafficApiTests(APITestCase):
    def setUp(self):
        TrafficPost.objects.create(
            source_type=TrafficPost.SourceType.TRAINING_DATASET,
            source_id='sample-traffic',
            text='Road blocked after a crash.',
            traffic_label=True,
            label_source=TrafficPost.LabelSource.TRAINING_DATASET,
            location_text='Main Street',
        )
        TrafficPost.objects.create(
            source_type=TrafficPost.SourceType.TRAINING_DATASET,
            source_id='sample-non-traffic',
            text='Enjoying a quiet day.',
            traffic_label=False,
            label_source=TrafficPost.LabelSource.TRAINING_DATASET,
        )

    def test_incident_list_filters_by_confirmed_binary_label(self):
        response = self.client.get('/api/incidents/', {'traffic': 'true'})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data['count'], 1)
        self.assertIs(response.data['results'][0]['traffic_label'], True)

    def test_summary_counts_training_labels_and_missing_enrichment(self):
        response = self.client.get('/api/incidents/summary/')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data['total_posts'], 2)
        self.assertEqual(response.data['traffic_posts'], 1)
        self.assertEqual(response.data['non_traffic_posts'], 1)
        self.assertEqual(response.data['geocoded_posts'], 0)
        self.assertEqual(response.data['timed_posts'], 0)

    def test_map_only_returns_rows_with_coordinates(self):
        response = self.client.get('/api/incidents/map/')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data['count'], 0)

    def test_classification_reports_unavailable_model(self):
        with patch(
            'incidents.api_views.classify_text',
            side_effect=ClassifierUnavailable('Train the model first.'),
        ):
            response = self.client.post(
                '/api/classify/',
                {'text': 'Traffic is stopped on the highway.'},
                format='json',
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.data['detail'], 'Train the model first.')

    def test_invalid_traffic_filter_is_rejected(self):
        response = self.client.get('/api/incidents/', {'traffic': 'yes'})

        self.assertEqual(response.status_code, 400)
