"""
HERBench PyTorch Dataset implementation.

Loads questions from HuggingFace dataset or local JSON files for evaluation.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class HERBenchDataset(Dataset):
    """
    PyTorch Dataset for HERBench evaluation.

    Supports loading from:
    1. HuggingFace dataset (recommended)
    2. Local JSON annotation files
    3. Legacy task JSON files in tasks/ directory
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        annotation_file: Optional[str] = None,
        hf_dataset_name: str = "DanBenAmi/HERBench",
        hf_config: str = "full",
        use_hf: bool = True,
        tasks: Optional[List[str]] = None,
        videos_dir: Optional[Path] = None,
    ):
        """
        Initialize HERBench dataset.

        Args:
            data_dir: Root directory containing data files (for local loading)
            annotation_file: Path to annotation JSON file (e.g., 'herbench_annotations.json' or 'herbench_annotations_lite.json')
            hf_dataset_name: HuggingFace dataset name
            hf_config: HuggingFace dataset config ('full' or 'lite')
            use_hf: Whether to load from HuggingFace (recommended)
            tasks: List of task names to filter (None = all tasks)
            videos_dir: Directory containing video files (defaults to data_dir/videos)
        """
        self.data_dir = Path(data_dir) if data_dir else None
        self.videos_dir = Path(videos_dir) if videos_dir else (self.data_dir / "videos" if self.data_dir else Path("./videos"))

        # Load questions
        if use_hf:
            self.questions = self._load_from_huggingface(hf_dataset_name, hf_config, tasks)
        elif annotation_file:
            self.questions = self._load_from_annotation_file(annotation_file, tasks)
        else:
            # Legacy: load from tasks directory
            if not self.data_dir:
                raise ValueError("data_dir must be provided when not using HuggingFace")
            self.tasks_dir = self.data_dir / "tasks"
            if not self.tasks_dir.exists():
                raise ValueError(f"Tasks directory not found: {self.tasks_dir}")
            self.questions = self._load_from_tasks_dir(tasks)

        logger.info(
            f"Loaded {len(self.questions)} questions from {len(self._get_unique_tasks())} unique tasks"
        )

    def _load_from_huggingface(self, dataset_name: str, config: str, task_filter: Optional[List[str]] = None) -> List[Dict]:
        """
        Load questions from HuggingFace dataset.

        Args:
            dataset_name: HuggingFace dataset identifier
            config: Dataset config ('full' or 'lite')
            task_filter: List of task names to filter (None = all)

        Returns:
            List of question dictionaries
        """
        try:
            from datasets import load_dataset

            logger.info(f"Loading HERBench dataset from HuggingFace: {dataset_name} (config: {config})")
            dataset = load_dataset(dataset_name, config, split="test")

            questions = []
            for item in dataset:
                # Convert HF dataset item to standard format
                q = dict(item)

                # Normalize field names (HF uses 'choices' and 'answer', code expects these)
                # No conversion needed, just filter if needed
                if task_filter and q.get('task_type') not in task_filter:
                    continue

                questions.append(q)

            logger.info(f"Loaded {len(questions)} questions from HuggingFace")
            return questions

        except ImportError:
            raise ImportError("Please install datasets: pip install datasets")
        except Exception as e:
            raise RuntimeError(f"Error loading from HuggingFace: {e}")

    def _load_from_annotation_file(self, annotation_file: str, task_filter: Optional[List[str]] = None) -> List[Dict]:
        """
        Load questions from a single JSON annotation file.

        Args:
            annotation_file: Path to annotation JSON file
            task_filter: List of task names to filter (None = all)

        Returns:
            List of question dictionaries
        """
        annotation_path = Path(annotation_file)
        if not annotation_path.is_absolute() and self.data_dir:
            annotation_path = self.data_dir / annotation_file

        try:
            with open(annotation_path, 'r') as f:
                all_questions = json.load(f)

            # Filter by task if specified
            if task_filter:
                questions = [q for q in all_questions if q.get('task_type') in task_filter]
            else:
                questions = all_questions

            logger.info(f"Loaded {len(questions)} questions from {annotation_path}")
            return questions

        except Exception as e:
            raise RuntimeError(f"Error loading annotation file {annotation_path}: {e}")

    def _load_from_tasks_dir(self, task_filter: Optional[List[str]] = None) -> List[Dict]:
        """
        Load questions from task JSON files (legacy format).

        Args:
            task_filter: List of task names to load (None = all)

        Returns:
            List of question dictionaries
        """
        questions = []

        # Find all JSON files in tasks directory
        json_files = sorted(self.tasks_dir.glob("*.json"))

        if not json_files:
            logger.warning(f"No JSON files found in {self.tasks_dir}")
            return questions

        for json_file in json_files:
            task_name = json_file.stem

            # Filter by task name if specified
            if task_filter and task_name not in task_filter:
                continue

            try:
                with open(json_file, 'r') as f:
                    task_questions = json.load(f)

                # Add task file name to each question
                for q in task_questions:
                    q['task_file'] = task_name
                    # Ensure video_path is absolute or relative to data_dir
                    if 'video_path' in q:
                        video_path = Path(q['video_path'])
                        if not video_path.is_absolute():
                            q['video_path'] = str(self.data_dir / q['video_path'])

                questions.extend(task_questions)

                logger.info(f"Loaded {len(task_questions)} questions from {task_name}")

            except Exception as e:
                logger.error(f"Error loading {json_file}: {e}")

        return questions

    def _get_unique_tasks(self) -> set:
        """Get set of unique task types in the dataset."""
        return set(q.get('task_type', q.get('task_file', 'unknown'))
                   for q in self.questions)

    def __len__(self) -> int:
        """Return number of questions in dataset."""
        return len(self.questions)

    def __getitem__(self, idx: int) -> Dict:
        """
        Get question at index.

        Args:
            idx: Question index

        Returns:
            Dictionary with question data:
                - question_id: Unique question identifier
                - question: Question text
                - candidates: List of answer candidates (with letter prefixes)
                - answer_choice: Correct answer letter (A-E)
                - answer_index: Correct answer index (0-4)
                - answer_text: Full answer text
                - video_path: Path to video file
                - task_type: Task category
                - metadata: Additional metadata
        """
        q = self.questions[idx]

        # Handle both HF format (choices/answer) and legacy format (candidates/answer_choice)
        candidates = q.get('choices', q.get('candidates', []))
        answer_choice = q.get('answer', q.get('answer_choice', 'A'))

        return {
            'question_id': q.get('question_id', f'Q{idx:04d}'),
            'question': q['question'],
            'candidates': candidates,
            'answer_choice': answer_choice,
            'answer_index': q.get('answer_index', 0),
            'answer_text': q.get('answer_text', ''),
            'video_path': q['video_path'],
            'video_id': q.get('video_id', ''),
            'task_type': q.get('task_type', q.get('task_file', 'unknown')),
            'metadata': q.get('metadata', {})
        }

    def get_task_statistics(self) -> Dict[str, int]:
        """
        Get question count per task type.

        Returns:
            Dictionary mapping task type to question count
        """
        task_counts = {}
        for q in self.questions:
            task_type = q.get('task_type', q.get('task_file', 'unknown'))
            task_counts[task_type] = task_counts.get(task_type, 0) + 1

        return task_counts


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate function for DataLoader.

    Since we process one question at a time during evaluation,
    this simply returns the first (and only) item in the batch.

    Args:
        batch: List of question dictionaries

    Returns:
        Single question dictionary
    """
    if len(batch) == 1:
        return batch[0]
    else:
        # If batch size > 1, return as list
        return {
            'batch': batch
        }
