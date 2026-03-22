import os
import urllib.request
import zipfile

def download_and_extract_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(script_dir, "dataset")
    zip_path = os.path.join(dataset_dir, "smsspamcollection.zip")
    
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir)
        
    print(f"Downloading dataset from {url}...")
    urllib.request.urlretrieve(url, zip_path)
    print("Download complete.")
    
    print("Extracting zip file...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(dataset_dir)
    print("Extraction complete.")
    
    os.remove(zip_path)
    print("Dataset is ready in the 'dataset' directory.")

if __name__ == "__main__":
    download_and_extract_data()
