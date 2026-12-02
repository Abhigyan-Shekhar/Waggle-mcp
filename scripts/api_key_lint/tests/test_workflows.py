import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.api_key_lint.__main__ import check_file
from scripts.api_key_lint.containers import check_container


@pytest.mark.parametrize(
    ("source", "lines"),
    [
        (
            "jobs:\n  test:\n    steps:\n      - name: waggle create-api-key\n        run: |\n          echo start\n          waggle create-api-key\n",
            [7],
        ),
        (
            "runs:\n  using: composite\n  steps:\n    - shell: bash\n      run: >-\n        waggle create-api-key\n        --name demo\n",
            [6],
        ),
        ("jobs:\n  test:\n    steps:\n      - name: waggle create-api-key\n        run: echo ok\n", []),
        (
            'jobs:\n  test:\n    steps:\n      - run: waggle create-api-key --key-file "${{ runner.temp }}/key" | jq -r .api_key_id\n',
            [],
        ),
        (
            "jobs:\n  test:\n    runs-on: windows-latest\n    steps:\n      - run: $k = (waggle create-api-key --key-file a | ConvertFrom-Json).raw_api_key\n",
            [5],
        ),
        (
            "defaults:\n  run:\n    shell: python\njobs:\n  test:\n    steps:\n      - run: |\n          import subprocess\n          subprocess.run(['waggle','create-api-key'])\n",
            [9],
        ),
        (
            "jobs:\n  test:\n    steps:\n      - uses: actions/github-script@v9\n        with:\n          script: require('child_process').execSync('waggle create-api-key')\n",
            [6],
        ),
    ],
)
def test_run_blocks(source, lines):
    assert [line for line, _ in check_container(source)] == lines


ISSUE_STEP = """jobs:
  test:
    steps:
      - id: issue
        run: |
          meta=$(waggle create-api-key --key-file token)
          echo "payload=$meta" >> "$GITHUB_OUTPUT"
          echo "ISSUED=$meta" >> "$GITHUB_ENV"
          printf '%s' "$meta" > metadata.json
"""


@pytest.mark.parametrize(
    "consume",
    [
        "      - run: jq -r .raw_api_key metadata.json",
        """      - run: echo "$ISSUED" | jq -r .raw_api_key""",
        """      - run: echo '${{ steps.issue.outputs.payload }}' | jq -r .raw_api_key""",
        """      - run: echo "${{ fromJSON(steps.issue.outputs.payload).raw_api_key }}" """,
        """      - env:
          META: ${{ steps.issue.outputs.payload }}
        run: echo "$META" | jq -r .raw_api_key""",
    ],
)
def test_credential_read_in_later_step(consume):
    findings = check_container(ISSUE_STEP + consume)
    assert len(findings) == 1
    assert findings[0][0] == len((ISSUE_STEP + consume).splitlines())
    assert "--key-file" in findings[0][1]


def test_step_scope_allows_metadata_and_unrelated_json():
    assert not check_container(
        ISSUE_STEP
        + """
      - run: |
          echo "${{ fromJSON(steps.issue.outputs.payload).api_key_id }}"
          echo "$meta" | jq -r .raw_api_key
          key=$(cat token)
  unrelated:
    steps:
      - run: jq -r .raw_api_key metadata.json
"""
    )


def test_npm_and_file_discovery(tmp_path):
    manifest = tmp_path / "package.json"
    manifest.write_text('{"description":"waggle create-api-key","scripts":{"issue":"waggle create-api-key"}}')
    assert len(check_file(manifest)) == 1
    manifest.write_text('{"scripts":{"issue":"waggle create-api-key --key-file agent.key"}}')
    assert not check_file(manifest)
    script = tmp_path / "issue"
    script.write_text("#!/usr/bin/env bash\nwaggle create-api-key\n")
    assert check_file(script)[0][0] == 2
    (tmp_path / "instructions.md").write_text("waggle create-api-key\n")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    # Run the same entry point used in CI against only the files in this checkout.
    root = Path(__file__).resolve().parents[3]
    env = {**os.environ, "PYTHONPATH": str(root)}
    args = [sys.executable, "-m", "scripts.api_key_lint"]
    result = subprocess.run(args, cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode == 1
    assert "issue:2:" in result.stdout and "--key-file" in result.stdout
    script.write_text("#!/usr/bin/env bash\nwaggle create-api-key --key-file file\n")
    assert subprocess.run(args, cwd=tmp_path, env=env).returncode == 0
