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
    In Colab, routes heavy data writes directly to the mounted Google Drive.
    Locally, writes to the project's internal data/ folder.
    """
    if is_colab():
        # Ensure the drive is mounted and standard paths exist
        drive_path = Path("/content/drive/MyDrive/UrbanFlow_Data/data")
        (drive_path / "raw").mkdir(parents=True, exist_ok=True)
        (drive_path / "processed").mkdir(parents=True, exist_ok=True)
        return drive_path
    else:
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
