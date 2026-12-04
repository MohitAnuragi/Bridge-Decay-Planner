import yaml


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def n_states(cfg):
    """Ratings 9..floor -> number of states (floor is absorbing)."""
    return 9 - cfg["model"]["floor_rating"] + 1
