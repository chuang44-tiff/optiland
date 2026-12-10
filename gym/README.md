# optivibe-gym

Lens-design RL environment scored with optiland. It lives on the `optivibe-gym`
branch of the optiland fork and installs on any Linux box:

```sh
pip install <repo root>          # optiland from this fork
pip install "<repo root>/gym[test]"
PATENT_GYM_DATA=/path/to/patent_gym pytest <repo root>/gym/tests
```

- The patent data path comes from `PATENT_GYM_DATA`; nothing is tied to one machine.
- Each optimization runs single-threaded. Set `OMP_NUM_THREADS=1` (and the MKL and
  OpenBLAS equivalents) in worker processes and run one worker per core.
- Model-facing text (episode instructions and report phrases) is loaded from data
  files, not written in this code.
