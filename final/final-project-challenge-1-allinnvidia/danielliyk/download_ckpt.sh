#!/bin/bash

# ================= Configuration =================
# Your Google Drive folder link
URL="https://drive.google.com/drive/folders/13QEjHh3rsYF26BpVmTrOdfXgNBCaQfDo"

# Target directory for the downloaded files
OUTPUT_DIR="./ckpt"
# =================================================

echo "=== Setting up environment ==="

# 2. Ensure the output directory exists
if [ ! -d "$OUTPUT_DIR" ]; then
    echo "Creating directory: $OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR"
fi

echo "=== Starting download from Google Drive ==="
echo "Source: $URL"
echo "Destination: $OUTPUT_DIR"

# 3. Execute download
# --folder: Indicates the URL is a folder
# --remaining-ok: Resumes download if interrupted, prevents re-downloading existing files
gdown --folder "$URL" -O "$OUTPUT_DIR" --remaining-ok

# 4. Check status
if [ $? -eq 0 ]; then
    echo "Download successful! All files are saved in: $OUTPUT_DIR"
else
    echo "Download failed."
    echo "Please ensure the Google Drive link permission is set to 'Anyone with the link'."
fi