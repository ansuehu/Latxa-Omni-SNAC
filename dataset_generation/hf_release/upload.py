"""Upload the folder written by pack.py to the Hub. Resumable: re-run it after an interruption.

    python dataset_generation/hf_release/upload.py /scratch/andoni.sudupe/hf_upload/Latxa-Omni-SNAC-data
"""

import argparse

from huggingface_hub import HfApi

parser = argparse.ArgumentParser()
parser.add_argument("folder")
parser.add_argument("--repo", default="Ansu/Latxa-Omni-SNAC-data")
parser.add_argument("--private", action="store_true")
parser.add_argument("--workers", type=int, default=8)
args = parser.parse_args()

api = HfApi()
api.create_repo(args.repo, repo_type="dataset", private=args.private, exist_ok=True)
api.upload_large_folder(repo_id=args.repo, repo_type="dataset", folder_path=args.folder, num_workers=args.workers)
