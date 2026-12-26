import csv
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from incidents.models import TrafficPost


class Command(BaseCommand):
    help = 'Import the labeled, headerless training CSV into the incident store.'

    def add_arguments(self, parser):
        parser.add_argument('--csv', dest='csv_path')
        parser.add_argument('--batch-size', type=int, default=1000)

    def handle(self, *args, **options):
        csv_path = Path(options['csv_path']) if options['csv_path'] else (
            settings.BASE_DIR.parents[2]
            / 'train_test_merged_dataset_class2_with_location.csv'
        )
        batch_size = options['batch_size']
        if batch_size < 1:
            raise CommandError('--batch-size must be greater than zero.')
        if not csv_path.is_file():
            raise CommandError(f'Training CSV not found: {csv_path}')

        existing_count = TrafficPost.objects.filter(
            source_type=TrafficPost.SourceType.TRAINING_DATASET,
        ).count()
        batch = []
        rows_read = 0
        duplicate_rows = 0
        seen_labels = {}

        with transaction.atomic(), csv_path.open(
            encoding='utf-8-sig',
            newline='',
        ) as csv_file:
            reader = csv.reader(csv_file)
            for row_number, row in enumerate(reader, start=1):
                if row_number == 1 and row and row[0].strip().lower() == 'label':
                    continue
                if len(row) != 4:
                    raise CommandError(
                        f'Expected 4 columns on row {row_number}; found {len(row)}.'
                    )

                label, source_id, text, location = (value.strip() for value in row)
                if label not in ('0', '1'):
                    raise CommandError(
                        f'Expected label 0 or 1 on row {row_number}; found {label!r}.'
                    )
                if not source_id or not text:
                    raise CommandError(
                        f'Row {row_number} is missing a source ID or text.'
                    )
                rows_read += 1
                if source_id in seen_labels:
                    if seen_labels[source_id] != label:
                        raise CommandError(
                            f'Source ID {source_id!r} has conflicting labels.'
                        )
                    duplicate_rows += 1
                    continue
                seen_labels[source_id] = label

                batch.append(TrafficPost(
                    source_type=TrafficPost.SourceType.TRAINING_DATASET,
                    source_id=source_id,
                    text=text,
                    traffic_label=(label == '1'),
                    label_source=TrafficPost.LabelSource.TRAINING_DATASET,
                    location_text=location,
                ))

                if len(batch) >= batch_size:
                    TrafficPost.objects.bulk_create(
                        batch,
                        batch_size=batch_size,
                        ignore_conflicts=True,
                    )
                    batch.clear()

            if batch:
                TrafficPost.objects.bulk_create(
                    batch,
                    batch_size=batch_size,
                    ignore_conflicts=True,
                )

        imported_count = TrafficPost.objects.filter(
            source_type=TrafficPost.SourceType.TRAINING_DATASET,
        ).count() - existing_count
        already_stored = rows_read - duplicate_rows - imported_count
        self.stdout.write(self.style.SUCCESS(
            f'Read {rows_read} rows; skipped {duplicate_rows} duplicate IDs; '
            f'added {imported_count} examples; {already_stored} were already stored.'
        ))
