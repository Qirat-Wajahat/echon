import urllib.request
import zipfile
import os

url = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"
zip_path = "ml/data/ravdess.zip"
extract_folder = "ml/data/ravdess_data"

def download_with_progress(url, dest):
    def report(block_num, block_size, total_size):
        downloaded = block_num * block_size
        percent = min(100, downloaded * 100 / total_size) if total_size > 0 else 0
        print(f"\rDownloading... {percent:.1f}% ({downloaded/1_000_000:.1f} MB / {total_size/1_000_000:.1f} MB)", end="")
    urllib.request.urlretrieve(url, dest, reporthook=report)
    print()  # newline after progress

# Delete old (possibly broken) file first
if os.path.exists(zip_path):
    os.remove(zip_path)
    print("Removed old incomplete zip file.")

print("Starting fresh download...")
download_with_progress(url, zip_path)

actual_size = os.path.getsize(zip_path) / 1_000_000
print(f"Downloaded file size: {actual_size:.1f} MB")

# Verify it's a valid, complete zip before extracting
try:
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        bad_file = zip_ref.testzip()
        if bad_file:
            print(f"WARNING: corrupt file inside zip: {bad_file}")
        else:
            print("Zip file integrity check: OK")
        zip_ref.extractall(extract_folder)
    print(f"Extracted to ./{extract_folder}")
except zipfile.BadZipFile:
    print("ERROR: This is not a valid zip file — download failed or was blocked.")
    exit()

# Count wav files
count = 0
for root, dirs, files in os.walk(extract_folder):
    for f in files:
        if f.endswith(".wav"):
            count += 1
print(f"Total .wav files found: {count}")     