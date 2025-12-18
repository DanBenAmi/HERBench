# HERBench Data

This directory is for local data storage if you choose to download the dataset files.

**Note:** HERBench is distributed through HuggingFace and the evaluation code loads data directly from there by default. You only need to download files locally if you want to work with them offline.

## HuggingFace Dataset

The HERBench dataset is hosted at: **https://huggingface.co/datasets/DanBenAmi/HERBench**

### Loading from HuggingFace (Recommended)

```python
from datasets import load_dataset

# Load full version (27,936 questions)
dataset = load_dataset("DanBenAmi/HERBench", "full")

# Load lite version (5,960 questions)
dataset = load_dataset("DanBenAmi/HERBench", "lite")

# Access a sample
sample = dataset['test'][0]
print(sample['question'])
print(sample['choices'])  # Note: HF format uses 'choices'
print(sample['answer'])   # Note: HF format uses 'answer'
```

## Local Download (Optional)

If you need the data locally:

```bash
# Download using the provided script
python scripts/download_data.py --output_dir ./HERBench

# Or download lite version only
python scripts/download_data.py --output_dir ./HERBench --version lite

# Or annotations only (no videos)
python scripts/download_data.py --output_dir ./HERBench --no-videos
```

## Data Format

The HuggingFace dataset uses **Parquet format** with the following schema:

```json
{
  "question_id": "TSO_0000",
  "video_id": "Alien - Earth Official Trailer FX",
  "video_path": "videos/trailers/Alien - Earth Official Trailer FX.mp4",
  "question": "The following 4 shots take place in the video:\n\n...",
  "choices": [
    "A. 1->2->3->4",
    "B. 4->1->3->2",
    "C. At least two descriptions...",
    "D. 1->4->3->2",
    "E. 1->4->2->3"
  ],
  "answer": "D",
  "answer_index": 3,
  "answer_text": "1->4->3->2",
  "task_type": "TSO",
  "source_dataset": "trailers",
  "duration": 145.5,
  "resolution": "1920x1080",
  "metadata_json": "{...}"
}
```

### Key Field Names

**HuggingFace format:**
- `choices` - List of answer options
- `answer` - Correct answer letter (A-E)
- `task_type` - Task category abbreviation
- `source_dataset` - Video source
- `duration` - Video duration in seconds
- `resolution` - Video resolution
- `metadata_json` - Additional metadata as JSON string

The evaluation code automatically handles both HuggingFace format and legacy local formats.

## Directory Structure (if downloaded locally)

```
data/
├── herbench_full.parquet       # Full version annotations
├── herbench_lite.parquet       # Lite version annotations
├── task_metadata.json          # Task descriptions
├── video_metadata.json         # Video information
└── README_DATA.md              # Detailed format documentation
```

Videos are stored separately in tar archives and extracted to:
```
videos/
├── trailers/
├── HD_EPIC/
├── PersonPath22/
└── WildTrack/
```
