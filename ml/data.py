import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingExample:
    source_id: str
    text: str
    location: str
    label: int


def load_training_examples(csv_path: Path) -> tuple[list[TrainingExample], int]:
    examples = []
    seen_labels = {}
    duplicates = 0
    with csv_path.open(encoding='utf-8-sig', newline='') as csv_file:
        for row_number, row in enumerate(csv.reader(csv_file), start=1):
            if row_number == 1 and row and row[0].strip().lower() == 'label':
                continue
            if len(row) != 4:
                raise ValueError(
                    f'Expected 4 columns on row {row_number}; found {len(row)}.'
                )

            label_text, source_id, text, location = (
                value.strip() for value in row
            )
            if label_text not in ('0', '1'):
                raise ValueError(
                    f'Expected label 0 or 1 on row {row_number}; '
                    f'found {label_text!r}.'
                )
            if not source_id or not text:
                raise ValueError(
                    f'Row {row_number} is missing a source ID or text.'
                )
            label = int(label_text)
            if source_id in seen_labels:
                if seen_labels[source_id] != label:
                    raise ValueError(
                        f'Source ID {source_id!r} has conflicting labels.'
                    )
                duplicates += 1
                continue

            seen_labels[source_id] = label
            examples.append(TrainingExample(
                source_id=source_id,
                text=text,
                location=location,
                label=label,
            ))

    if not examples:
        raise ValueError(f'No training examples found in {csv_path}.')
    return examples, duplicates
