import os
import zipfile
import requests
from tqdm import tqdm

def download_tess():
    """Download TESS dataset from UToronto"""
    print("Downloading TESS dataset from University of Toronto...")
    
    # Create directory
    tess_dir = "data/raw/TESS"
    os.makedirs(tess_dir, exist_ok=True)
    
    # UToronto direct link
    url = "https://tspace.library.utoronto.ca/bitstream/1807/24487/2/TESS%20Toronto%20emotional%20speech%20set%20data.zip"
    
    zip_path = os.path.join(tess_dir, "tess.zip")
    
    print(f"Downloading from: {url}")
    print("This may take 2-3 minutes (280MB)...")
    
    try:
        # Download with progress bar
        response = requests.get(url, stream=True)
        response.raise_for_status()  # Check for HTTP errors
        total_size = int(response.headers.get('content-length', 0))
        
        with open(zip_path, 'wb') as f, tqdm(
            desc="Downloading",
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for data in response.iter_content(chunk_size=8192):
                f.write(data)
                pbar.update(len(data))
        
        print("✓ Download complete!")
        print("Extracting...")
        
        # Extract
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # Get total files for progress bar
            file_list = zip_ref.namelist()
            with tqdm(total=len(file_list), desc="Extracting") as pbar:
                for file in file_list:
                    zip_ref.extract(file, tess_dir)
                    pbar.update(1)
        
        print(f"✓ TESS extracted to: {tess_dir}")
        
        # Clean up
        os.remove(zip_path)
        
        # Check structure
        extracted_folder = os.path.join(tess_dir, "TESS Toronto emotional speech set data")
        if os.path.exists(extracted_folder):
            print(f"✓ Main folder: {extracted_folder}")
            
            # List emotion folders
            emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
            for emotion in emotions:
                emotion_path = os.path.join(extracted_folder, emotion)
                if os.path.exists(emotion_path):
                    files = [f for f in os.listdir(emotion_path) if f.endswith('.wav')]
                    print(f"  {emotion}: {len(files)} files")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        
        # Clean up corrupted file
        if os.path.exists(zip_path):
            os.remove(zip_path)
        
        return False

if __name__ == "__main__":
    success = download_tess()
    
    if success:
        print("\n" + "="*60)
        print("✅ TESS DOWNLOAD SUCCESSFUL!")
        print("="*60)
        print("\nNow run:")
        print("python scripts/run_tess_combined.py")
    else:
        print("\n" + "="*60)
        print("⚠ MANUAL DOWNLOAD REQUIRED")
        print("="*60)
        print("1. Go to: https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess")
        print("2. Click 'Download' (requires free Kaggle account)")
        print("3. Extract the zip file to: data/raw/TESS/")
        print("4. The structure should be:")
        print("   data/raw/TESS/TESS Toronto emotional speech set data/")
        print("   ├── angry/")
        print("   ├── disgust/")
        print("   ├── fear/")
        print("   ├── happy/")
        print("   ├── neutral/")
        print("   ├── sad/")
        print("   └── surprise/")