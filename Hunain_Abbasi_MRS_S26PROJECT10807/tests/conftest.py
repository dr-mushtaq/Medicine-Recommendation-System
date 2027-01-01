import os

# Deterministic, conservative defaults for the whole suite.
os.environ.setdefault("MEDIGUIDE_API_KEY", "test-key")
os.environ.pop("MEDIGUIDE_SHOW_MEDICATIONS", None)
os.environ.pop("MEDIGUIDE_ENABLE_TENSORFLOW", None)
os.environ.pop("MEDIGUIDE_ENABLE_NEURAL_NLP", None)
os.environ.pop("MEDIGUIDE_ANALYTICS", None)
