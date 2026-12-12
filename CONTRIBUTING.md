# Contributing

## Team and responsibilities

| Member | Role | Responsibilities |
|---|---|---|
| Lâm Quốc Đạt | Project lead, ML/system engineer | Business case, AAP platform, walkway algorithm, architecture, demo |
| _Member 2 (to be filled in)_ | _Role_ | _Responsibilities_ |
| _Member 3 (to be filled in)_ | _Role_ | _Responsibilities_ |
| _Member 4 (to be filled in)_ | _Role_ | _Responsibilities_ |

Each member updates their own row in a pull request.

## Workflow

1. Create a branch from `main`: `feat/<topic>`, `fix/<topic>`, `docs/<topic>` or `test/<topic>`.
2. Keep commits small with a clear message: `feat(checker): exempt cleaning staff`.
3. Run the checks locally before pushing:
   ```bash
   export PYTHONPATH=src:.
   ruff check .
   pytest -q
   python scripts/export_openapi.py --check
   ```
4. Open a pull request to `main`. CI must be green and one other member reviews.

## Rules

- Never commit factory footage, screenshots with people, camera addresses, passwords or tokens.
- New decision logic needs a unit test; new endpoints need an integration test.
- When the API changes, regenerate `docs/openapi.json` with `python scripts/export_openapi.py`.
- When thresholds or data change, rerun `pipeline.calibrate` and `pipeline.evaluate` and commit
  `models/walkway_params.json` and `reports/evaluation.json`.
