#!/usr/bin/env python3
"""
Download HERBench dataset from HuggingFace.

This script downloads the HERBench dataset including:
1. Annotation files (parquet format)
2. Metadata files
3. Videos (optional - can be streamed directly)

The dataset is hosted at: https://huggingface.co/datasets/DanBenAmi/HERBench

Usage:
    # Download full version (27,936 questions, ~161 GB with videos)
    python scripts/download_data.py --output_dir ./HERBench

    # Download lite version only (~5,960 questions, ~35 GB with videos)
    python scripts/download_data.py --output_dir ./HERBench --version lite

    # Download annotations only (no videos, ~6 MB)
    python scripts/download_data.py --output_dir ./HERBench --no-videos
"""

import argparse
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def download_from_huggingface(output_dir: Path, version: str = "full", download_videos: bool = True):
    """
    Download HERBench data from HuggingFace.

    Args:
        output_dir: Directory to save data
        version: Dataset version ('full' or 'lite')
        download_videos: Whether to download video files
    """
    try:
        from huggingface_hub import snapshot_download

        repo_id = "DanBenAmi/HERBench"

        logger.info(f"Downloading HERBench {version} version from HuggingFace...")
        logger.info(f"Repository: https://huggingface.co/datasets/{repo_id}")

        # Determine what to download
        if download_videos:
            if version == "lite":
                # Download lite version with videos
                logger.info("Downloading LITE version (5,960 questions, ~35 GB)")
                allow_patterns = [
                    "data/herbench_lite.parquet",
                    "data/*metadata.json",
                    "videos/videos.tar.part.00",
                    "videos/videos.tar.part.01",
                    "videos/videos.tar.part.02",
                    "videos/videos.tar.part.03",
                    "videos/videos_lite_info.txt",
                    "videos/videos.tar.checksums.txt"
                ]
            else:
                # Download full version with all videos
                logger.info("Downloading FULL version (27,936 questions, ~161 GB)")
                allow_patterns = None  # Download everything
        else:
            # Download annotations only
            logger.info(f"Downloading {version} annotations only (no videos, ~6 MB)")
            if version == "lite":
                allow_patterns = ["data/herbench_lite.parquet", "data/*metadata.json"]
            else:
                allow_patterns = ["data/*.parquet", "data/*metadata.json"]

        # Download from HuggingFace
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=output_dir,
            allow_patterns=allow_patterns
        )

        logger.info(f"\n✓ Download completed successfully!")
        logger.info(f"Data saved to: {output_dir}")

        if download_videos and version in ["full", "lite"]:
            videos_dir = output_dir / "videos"
            if videos_dir.exists():
                logger.info("\nTo extract videos, run:")
                if version == "lite":
                    logger.info(f"  cd {videos_dir}")
                    logger.info("  cat videos.tar.part.{{00..03}} > videos_lite.tar")
                    logger.info("  tar -xvf videos_lite.tar")
                else:
                    logger.info(f"  cd {videos_dir}")
                    logger.info("  cat videos.tar.part.* > videos_full.tar")
                    logger.info("  tar -xvf videos_full.tar")

        logger.info("\nYou can now load the dataset using:")
        logger.info("  from datasets import load_dataset")
        logger.info(f"  dataset = load_dataset('DanBenAmi/HERBench', '{version}')")

    except ImportError:
        logger.error(
            "huggingface_hub not installed. "
            "Install with: pip install huggingface_hub"
        )
        raise
    except Exception as e:
        logger.error(f"Error downloading from HuggingFace: {e}")
        raise


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Download HERBench dataset from HuggingFace",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--output_dir',
        type=Path,
        default=Path('./HERBench'),
        help='Output directory for data (default: ./HERBench)'
    )
    parser.add_argument(
        '--version',
        type=str,
        choices=['full', 'lite'],
        default='full',
        help='Dataset version: full (27,936 questions) or lite (5,960 questions)'
    )
    parser.add_argument(
        '--no-videos',
        action='store_true',
        help='Download annotations only, skip video files'
    )

    args = parser.parse_args()

    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Version: {args.version}")
    logger.info(f"Download videos: {not args.no_videos}")

    # Download data
    download_from_huggingface(args.output_dir, args.version, not args.no_videos)

    logger.info("\nDownload completed!")


if __name__ == "__main__":
    main()
