#!/usr/bin/env bash
# Check that the raw dataset files in data/ are the exact versions used in the paper.
set -e
cd "$(dirname "$0")/../data"
sha256sum -c ../configs/data_checksums.sha256
