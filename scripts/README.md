Entry points (run from `src/`, they import each other as flat modules):

- `smoke_test.py` : synthetic build + forward, optional Core ML parity (no data needed).
- `make_chart.py` : redraws `media/latency_size_vs_ap.png` from `results/students.csv`.
- `fastvit_v2_launch.sh` : the launcher that ran the FastViT v2 variants side by side on one GPU box (paths follow a `work/{code,data,out,scores}` layout).
