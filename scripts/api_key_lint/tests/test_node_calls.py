import pytest

from scripts.api_key_lint.node_calls import check_node


@pytest.mark.parametrize(
    "source",
    [
        'import { spawnSync as run } from "node:child_process";\nrun("waggle", ["create-api-key"]);',
        'const { execFile } = require("child_process");\nexecFile("waggle-mcp", ["create-api-key", "--key-file"]);',
        'import * as cp from "child_process";\ncp.execSync("waggle create-api-key --tenant-id a");',
        'import cp from "child_process";\ncp.spawn("waggle", ["create-api-key", "--key-file="]);',
    ],
)
def test_requires_key_file_at_the_call_site(source):
    [(line, message)] = check_node(source)
    assert line == 2
    assert "--key-file" in message


@pytest.mark.parametrize(
    "consumer",
    [
        "JSON.parse(proc.stdout.toString()).raw_api_key",
        'const {stdout: text} = proc; JSON.parse(text)["raw_api_key"]',
        "const obj = JSON.parse(proc.stdout); const {raw_api_key: key} = obj",
        "const waggleApiKey = proc.stdout.trim()",
    ],
)
def test_stdout_does_not_deliver_the_key(consumer):
    src = """const {spawnSync: run} = require("node:child_process");
const args = ["create-api-key", "--key-file", destination];
const proc = run("waggle-mcp", args);
"""
    [(line, message)] = check_node(src + consumer)
    assert line == 4
    assert "stdout" in message


def test_execfile_callback_stdout_and_spawn_stream():
    src = """import {spawn, execFile} from "child_process";
const args = ["create-api-key", "--key-file=file"];
execFile("waggle", args, (err, data) => JSON.parse(data).raw_api_key);
spawn("waggle", args).stdout.on("data", chunk => JSON.parse(chunk).raw_api_key);"""
    assert [line for line, _ in check_node(src)] == [3, 4]


def test_keeps_metadata_and_file_reads_and_unrelated_calls():
    src = """import cp from "node:child_process";
const out = cp.execFileSync("waggle", ["create-api-key", "--key-file", path]);
const id = JSON.parse(out).api_key_id;
const apiKey = fs.readFileSync(path, "utf8");
const unrelated = JSON.parse(cp.execSync("other create-api-key")).raw_api_key;
const help = cp.execSync("waggle create-api-key --help");
someLibrary.spawn("waggle", ["create-api-key"]);"""
    assert check_node(src) == []


def test_typescript_and_template_literal_shell_command():
    src = """import {execSync} from "child_process";
const path: string = "dest";
const metadata = execSync(`waggle create-api-key --key-file ${path}`);
const credential = JSON.parse(metadata.toString()).raw_api_key;"""
    [(line, _)] = check_node(src, typescript=True)
    assert line == 4


def test_locally_constructed_argv_respects_spread_and_push():
    src = """import {spawnSync} from "node:child_process";
const command = ["create-api-key"];
const args = [...command, "--tenant-id", "ci"];
spawnSync("waggle", args);
args.push("--key-file", destination);
const proc = spawnSync("waggle", args);
JSON.parse(proc.stdout).raw_api_key;"""
    assert [line for line, _ in check_node(src)] == [4, 7]
