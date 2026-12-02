import pytest

from scripts.api_key_lint.shell import check_shell


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("# a comment\nwaggle-mcp create-api-key --tenant-id acme", 2),
        ("result=$(waggle create-api-key)\nwaggle create-api-key --key-file other", 1),
        ("waggle create-api-key; echo --key-file never", 1),
        ("waggle create-api-key # --key-file commented", 1),
        ("waggle create-api-key --key-file --tenant-id acme", 1),
        ("waggle create-api-key --key-file=/dev/stdout", 1),
        ("waggle create-api-key --key-file ./secret | jq -r '.raw_api_key'", 1),
        ("meta=$(waggle create-api-key --key-file k)\necho \"$meta\" | jq -r '.raw_api_key'", 2),
        ('meta=$(waggle create-api-key --key-file k)\njq -r \'.["raw_api_key"]\' <<< "$meta"', 2),
        ("waggle create-api-key --key-file k > meta.json\njq -r .raw_api_key <meta.json", 2),
        ("waggle create-api-key --key-file k > token.txt", 1),
        ('export WAGGLE_API_KEY="$(waggle create-api-key --key-file k)"', 1),
        ("waggle create-api-key --key-file k | read -r token", 1),
        ('echo "WAGGLE_API_KEY=$(waggle create-api-key --key-file k)" >> "$GITHUB_ENV"', 1),
        ("waggle create-api-key --key-file k | tee ./token", 1),
        ("bash -c 'waggle-mcp create-api-key'", 1),
    ],
)
def test_unsafe_shell_caller(source, line):
    findings = check_shell(source)
    assert [n for n, _ in findings] == [line]
    assert "--key-file" in findings[0][1]


@pytest.mark.parametrize(
    "source",
    [
        r'''waggle-mcp create-api-key \
            --tenant-id t \
            "--key-file" "$HOME/my key"''',
        'waggle create-api-key --key-file="$destination"',
        "waggle create-api-key --help",
        """waggle create-api-key --key-file k | jq -r '.name // "unnamed key"'""",
        "echo 'waggle create-api-key'; other create-api-key",
        "cat <<'TEXT'\nwaggle create-api-key\nTEXT",
        'meta=$(waggle create-api-key --key-file k)\nkey_id=$(echo "$meta" | jq -r .api_key_id)',
        "key=$(waggle create-api-key --key-file k | jq -r .prefix)",
        "waggle create-api-key --key-file k\nkey=$(cat k)",
        "waggle create-api-key --key-file k\njq -r .raw_api_key unrelated.json",
        'meta=$(waggle create-api-key --key-file k)\nmeta=other\necho "$meta" | jq .raw_api_key',
    ],
)
def test_allowed_shell_caller(source):
    assert check_shell(source) == []
