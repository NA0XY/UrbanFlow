import os
import sys
from pathlib import Path

def is_colab():
    """
    Check if the script is running inside Google Colab.
    Checking sys.modules fails in subprocesses, so we also check for the /content/drive path.
    """
    return 'google.colab' in sys.modules or os.path.exists('/content/drive')

def get_base_dir():
    """
    Get the absolute path of the project repository.
    In Colab, this assumes the repo was cloned to /content/Geospatial-Urban-Flood-Analytics.
    Locally, it calculates the path dynamically.
    """
    if is_colab():
        return Path("/content/Geospatial-Urban-Flood-Analytics")
    else:
        return Path(os.path.abspath(__file__)).parent.parent

def get_data_dir():
    """
    Get the absolute path for data storage.
    1. Check for DATA_ROOT environment variable (highest priority).
    2. In Colab, routes heavy data writes directly to the mounted Google Drive.
    3. On the server, prefer repo-local staged data when available.
    4. Otherwise, write to the project's internal data/ folder.
    """
    # 1. Environment variable override
    env_root = os.environ.get("DATA_ROOT")
    if env_root:
        p = Path(env_root)
        if p.name == "data": return p
        return p / "data"

    if is_colab():
        # 2. Google Colab
        drive_path = Path("/content/drive/MyDrive/UrbanFlow_Data/data")
        try:
            (drive_path / "raw").mkdir(parents=True, exist_ok=True)
            (drive_path / "processed").mkdir(parents=True, exist_ok=True)
        except:
            pass # Drive might not be mounted yet
        return drive_path
    else:
        # 3. Local / Generic Server: prefer repo-local staged data if it exists
        staged_path = get_base_dir() / "local_stage" / "data"
        if staged_path.exists():
            return staged_path

        # 4. Fallback to repo data directory
        return get_base_dir() / "data"

def get_weights_dir():
    """Get the absolute path for model weights storage."""
    if is_colab():
        drive_path = Path("/content/drive/MyDrive/UrbanFlow_Data/weights")
        drive_path.mkdir(parents=True, exist_ok=True)
        return drive_path
    else:
        return get_base_dir() / "weights"

def get_config_path():
    """Get the path to the cities.yaml configuration."""
    return get_base_dir() / "configs" / "cities.yaml"
