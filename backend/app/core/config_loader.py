# Utility to read configs/cities.yaml
import yaml
from pathlib import Path

CONFIG_PATH = Path(__file__).parent.parent.parent.parent / "configs" / "cities.yaml"

def load_cities_config():
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)
        return cfg.get("cities", cfg)
