import csv
import tempfile
import unittest
from pathlib import Path

from .data import load_training_examples


class LoadTrainingExamplesTests(unittest.TestCase):
    def test_reads_headerless_rows_and_preserves_the_confirmed_label_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'training.csv'
            with path.open('w', encoding='utf-8', newline='') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(['1', 'post-1', 'Road is blocked', 'Main Street'])
                writer.writerow(['0', 'post-2', 'A quiet day', ''])

            examples, duplicate_count = load_training_examples(path)

        self.assertEqual([example.label for example in examples], [1, 0])
        self.assertEqual(examples[0].location, 'Main Street')
        self.assertEqual(duplicate_count, 0)

    def test_skips_repeated_ids_before_the_train_test_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'training.csv'
            path.write_text(
                '1,post-1,First copy,Main Street\n'
                '1,post-1,Repeated copy,Main Street\n',
                encoding='utf-8',
            )

            examples, duplicate_count = load_training_examples(path)

        self.assertEqual(len(examples), 1)
        self.assertEqual(duplicate_count, 1)

    def test_rejects_repeated_ids_with_conflicting_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'training.csv'
            path.write_text(
                '1,post-1,Traffic event,Main Street\n'
                '0,post-1,Non-traffic text,Main Street\n',
                encoding='utf-8',
            )

            with self.assertRaisesRegex(ValueError, 'conflicting labels'):
                load_training_examples(path)

    def test_rejects_unknown_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'training.csv'
            path.write_text('2,post-1,Unexpected label,Somewhere\n', encoding='utf-8')

            with self.assertRaisesRegex(ValueError, 'label 0 or 1'):
                load_training_examples(path)


if __name__ == '__main__':
    unittest.main()
