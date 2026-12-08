# Example images

This folder contains sample rider images that can be used to try the
command-line inference script. From the project root, run:

```bash
uv run python src/helmet_detection/inference.py --source media/helmet.jpg
```

The annotated result is saved under `runs/inference/`. You can pass another
image path with `--source`. Images in this folder are examples, not training
data, and predictions are not guaranteed to be correct.
