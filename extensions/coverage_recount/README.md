# Coverage recount

The two implementations use the same exposure-counting rules. Implementation A checks the original Git blobs; implementation B reads the CSV with the standard library. Supply the original dataset separately, using `--input`, `--protocol`, `--research-repo` and `--outdir`. Implementation B accepts existing directory paths for the unused arguments.

```bash
python -B -m unittest discover -s extensions/coverage_recount/tests -v
```

The aggregate matrix records the historical recount.
