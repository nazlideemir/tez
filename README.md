## Startup Interviews annotation and modeling baseline

The `research_pipeline/` directory adds a separate workflow for the pinned
English Hugging Face `startup-interviews` dataset. It creates a human
annotation CSV for Invention Passion, Growth Orientation, and Circular Economy
Orientation, then provides a grouped TF-IDF + linear SVM baseline after labels
have been reviewed. It does not generate research labels automatically.

Read [research_pipeline/README_TR.md](research_pipeline/README_TR.md) for setup,
annotation, license, and dataset-suitability notes. The dataset is
CC-BY-NC-2.0 and should be treated as a pilot resource: its speakers are not
all verified founders. Raw data and model outputs remain excluded from Git.
