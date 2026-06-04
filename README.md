# OCR Engine

A comprehensive Optical Character Recognition (OCR) engine for extracting text from documents with handwriting detection, accuracy analysis, and PDF processing capabilities.

---

## Table of Contents
- [Local Setup](#local-setup)
- [Google Colab Setup](#google-colab-setup)
- [Usage](#usage)
- [Features](#features)
- [Project Structure](#project-structure)

---

## Local Setup

### Prerequisites
- Python 3.8+
- pip or `uv` package manager
- Git

### Installation Steps

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd OCR-Engine
   ```

2. **Create a virtual environment** (optional but recommended)
   ```bash
   uv venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   # Using pip
   pip install -r requirement.txt
   
   # Or using uv (faster)
   uv pip install -r requirement.txt
   ```

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

5. **Run the application**
   ```bash
   python main.py
   ```

### API Server (FastAPI)

To run the FastAPI server locally:
```bash
python -m uvicorn root.fast_api:app --reload --port 8000

uv run main.py <file_name>
#example
uv run main.py Batch24/884.jpeg
```

Access the API at: `http://localhost:8000`

---

## Google Colab Setup

### Method 1: Using ZIP File Import (Recommended)

1. **On your local PC:**
   - Create a ZIP file of the entire OCR-Engine project (excluding `.venv` and `__pycache__`)
   - Or use this command:
     ```bash
     zip -r OCR-Engine.zip . -x ".venv/*" "__pycache__/*" ".git/*" "*.pyc" "outputs/*"
     ```

2. **In Google Colab:**
   ```python
   # Upload the ZIP file manually via file uploader
   from google.colab import files
   uploaded = files.upload()
   
   # Extract the ZIP file
   import zipfile
   zip_file = list(uploaded.keys())[0]
   with zipfile.ZipFile(zip_file, 'r') as zip_ref:
       zip_ref.extractall('/content/')
   ```

2(ii). also upload the batch

3. **Change to project directory and install dependencies:**
   ```python
   %cd /content/OCR-Engine
   !pip install -r requirement.txt
   !python main.py <file_name>
   ```

4. **Run the pipeline:**
   ```python
   exec(open('main.py').read())
   ```

### Method 2: Google Drive Integration (Persistent Storage)

**Note:** Google Drive mounting is resilient to connection breaks. If the connection drops, mounted files remain accessible within the session.

1. **Mount Google Drive:**
   ```python
   from google.colab import drive
   drive.mount('/content/gdrive')
   ```

2. **Option A - Clone from Drive (if repo is stored there):**
   ```python
   !git clone "file:///content/gdrive/My Drive/Path/To/OCR-Engine" /content/OCR-Engine
   ```

3. **Option B - Symlink project files to Drive:**
   ```python
   import shutil
   import os
   
   # Copy project files from Drive to Colab workspace
   project_dir = "/content/gdrive/My Drive/OCR-Engine"
   work_dir = "/content/OCR-Engine"
   
   if os.path.exists(project_dir):
       shutil.copytree(project_dir, work_dir)
   ```

4. **Configure output paths to save to Drive:**
   ```python
   %cd /content/OCR-Engine
   
   # Update output paths in environment
   import os
   os.environ['OUTPUT_DIR'] = '/content/gdrive/My Drive/OCR-Engine-Output'
   os.makedirs(os.environ['OUTPUT_DIR'], exist_ok=True)
   ```

5. **Install dependencies:**
   ```python
   !pip install -r requirement.txt
   ```

### Complete Colab Notebook Template

```python
# Cell 1: Mount Drive and extract project
from google.colab import drive, files
import zipfile
import os

# Mount Drive
drive.mount('/content/gdrive')

# Option A: Upload ZIP file
uploaded = files.upload()
zip_file = list(uploaded.keys())[0]
with zipfile.ZipFile(zip_file, 'r') as zip_ref:
    zip_ref.extractall('/content/')

# Or Option B: Copy from Drive
# shutil.copytree('/content/gdrive/My Drive/OCR-Engine', '/content/OCR-Engine')

# Cell 2: Install dependencies
%cd /content/OCR-Engine
!pip install -r requirement.txt

# Cell 3: Run the OCR pipeline
exec(open('main.py').read())

# Cell 4: Save results to Drive
import shutil
output_dir = '/content/OCR-Engine/outputs'
drive_output = '/content/gdrive/My Drive/OCR-Results'
os.makedirs(drive_output, exist_ok=True)
shutil.copytree(output_dir, f'{drive_output}/results', dirs_exist_ok=True)
```
