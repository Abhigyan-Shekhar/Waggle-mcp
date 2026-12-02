from textwrap import dedent

import pytest

from scripts.api_key_lint.python_calls import check_python


@pytest.mark.parametrize(
    "call",
    [
        'subprocess.run(["waggle-mcp", "create-api-key", "--tenant-id", tenant])',
        'from subprocess import check_output as run\nrun(args=("waggle", "create-api-key"))',
        'import subprocess as sp\ncmd = [sys.executable, "-m", "waggle.server", "create-api-key"]\nsp.Popen(cmd)',
        'subprocess.check_call(shlex.split("waggle-mcp create-api-key"))',
        'subprocess.run(["bash", "-lc", "waggle create-api-key"])',
        'await asyncio.create_subprocess_exec("waggle", "create-api-key")',
        'subprocess.run("waggle-mcp create-api-key --tenant-id tenant", shell=True)',
    ],
)
def test_requires_key_file(call):
    findings = check_python(call)
    assert len(findings) == 1
    assert "--key-file" in findings[0][1]


@pytest.mark.parametrize(
    "read",
    [
        'json.loads(proc.stdout)["raw_api_key"]',
        'json.loads(proc.stdout)["api_key"]',
        'meta = json.loads(proc.stdout.decode())\nprint(meta.get("raw_api_key"))',
        'out = proc.stdout\nmeta = json.loads(s=out)\ncredential = meta["raw_api_key"]',
        "key = proc.stdout.strip()",
        "WAGGLE_API_KEY = proc.stdout.strip()",
        'buf, err = proc.communicate()\nvalue = json.loads(buf).get("raw_api_key")',
    ],
)
def test_detects_stdout_reads(read):
    source = 'cmd = ["waggle", "create-api-key", "--key-file", dest]\nproc = subprocess.Popen(cmd)\n' + read
    ((line, message),) = check_python(source)
    assert line == len(source.splitlines())
    assert "--key-file" in message and "stdout" in message


def test_check_output_and_imported_json_loads():
    code = dedent("""\
        from subprocess import check_output
        from json import loads
        result = check_output(["waggle-mcp", "create-api-key", "--key-file=secret"])
        raw = loads(result.rstrip())["raw_api_key"]
    """)
    assert [line for line, _ in check_python(code)] == [4]


def test_keeps_metadata_file_reads_and_unrelated_values_valid():
    code = dedent("""\
        cmd = ["waggle", "create-api-key"]
        cmd += ["--key-file", path]
        result = subprocess.run(cmd, capture_output=True)
        metadata = json.loads(result.stdout)
        key_id = metadata["api_key_id"]
        raw_api_key = path.read_text().strip()
        def independent(metadata):
            return metadata["raw_api_key"]
        metadata = get_independent_response()
        key = metadata.get("raw_api_key")
        parser.add_parser("create-api-key")
        subprocess.run(["echo", "waggle", "create-api-key"])
        subprocess.run(["waggle", "create-api-key", "--help"])
    """)
    assert check_python(code) == []


def test_list_construction():
    code = dedent("""\
        cmd = ["waggle", "create-api-key"]
        options = []
        options.extend(["--key-file", path])
        subprocess.run([*cmd, *options])
        cmd.append(f"--key-file={path}")
        subprocess.run(cmd)
    """)
    assert check_python(code) == []
