import argparse
import json
from pathlib import Path

from .data import load_training_examples


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError('value must be greater than zero')
    return parsed


def main():
    parser = argparse.ArgumentParser(
        description='Fine-tune BERT to identify traffic-related posts.'
    )
    repository_root = Path(__file__).resolve().parent.parent
    parser.add_argument(
        '--csv',
        type=Path,
        default=repository_root / 'train_test_merged_dataset_class2_with_location.csv',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=repository_root
        / 'Source_Code'
        / 'Frame_work_Django'
        / 'buttonpython'
        / 'artifacts'
        / 'traffic-bert',
    )
    parser.add_argument('--model-name', default='bert-base-uncased')
    parser.add_argument('--epochs', type=positive_int, default=3)
    parser.add_argument('--batch-size', type=positive_int, default=8)
    parser.add_argument('--max-length', type=positive_int, default=128)
    args = parser.parse_args()

    try:
        import torch
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        from sklearn.model_selection import train_test_split
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            'Install the optional training dependencies with '
            '`python -m pip install -r requirements-ml.txt`.'
        ) from exc

    examples, duplicate_count = load_training_examples(args.csv)
    print(
        f'Using {len(examples)} unique posts; '
        f'skipped {duplicate_count} duplicate source IDs.'
    )
    train_examples, test_examples = train_test_split(
        examples,
        test_size=0.2,
        random_state=42,
        stratify=[example.label for example in examples],
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    class PostDataset(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.encodings = tokenizer(
                [row.text for row in rows],
                truncation=True,
                max_length=args.max_length,
            )
            self.labels = [row.label for row in rows]

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            item = {
                key: torch.tensor(value[index])
                for key, value in self.encodings.items()
            }
            item['labels'] = torch.tensor(self.labels[index], dtype=torch.long)
            return item

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label={0: 'NON_TRAFFIC', 1: 'TRAFFIC'},
        label2id={'NON_TRAFFIC': 0, 'TRAFFIC': 1},
    )
    train_dataset = PostDataset(train_examples)
    test_dataset = PostDataset(test_examples)

    def compute_metrics(prediction):
        predicted_labels = prediction.predictions.argmax(axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            prediction.label_ids,
            predicted_labels,
            average='binary',
            zero_division=0,
        )
        return {
            'accuracy': accuracy_score(prediction.label_ids, predicted_labels),
            'precision': precision,
            'recall': recall,
            'f1': f1,
        }

    training_args = TrainingArguments(
        output_dir=str(args.output / 'checkpoints'),
        eval_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        greater_is_better=True,
        logging_strategy='epoch',
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        weight_decay=0.01,
        seed=42,
        report_to='none',
        save_total_limit=2,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    print(
        f'Training on {len(train_examples)} examples; '
        f'evaluating on {len(test_examples)} examples.'
    )
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(args.output)
    (args.output / 'metrics.json').write_text(
        json.dumps(metrics, indent=2),
        encoding='utf-8',
    )
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
