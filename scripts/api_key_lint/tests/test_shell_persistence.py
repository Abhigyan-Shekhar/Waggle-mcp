import pytest

from scripts.api_key_lint.shell import WORKFLOW_METADATA, check_shell


def test_distinguishes_persistent_files_from_local_variables():
    files, variables = set(), {"INHERITED"}
    issue = 'meta=$(waggle create-api-key --key-file cred)\nprintf "%s" "$meta" > meta.json'
    assert check_shell(issue, files=files, variables=variables) == []
    assert files == {"meta.json"}
    assert variables == {"INHERITED"}
    assert check_shell("jq -r .api_key_id meta.json", files=files) == []
    assert check_shell("jq -r .raw_api_key meta.json", files=files)
    assert check_shell('jq -r .raw_api_key <<< "$meta"', files=files, variables=variables) == []
    assert check_shell("echo unrelated > meta.json", files=files) == []
    assert not files


@pytest.mark.parametrize(
    ("command", "key", "name"),
    [
        ('echo "meta-info=$meta" >> "$GITHUB_OUTPUT"', "outputs", "meta-info"),
        ('printf \'INFO=%s\\n\' "$meta" >> "${GITHUB_ENV}"', "env", "INFO"),
    ],
)
def test_tracks_named_github_exports(command, key, name):
    exports = {}
    assert check_shell("meta=$(waggle create-api-key --key-file cred)\n" + command, exports=exports) == []
    assert exports == {key: {name}}
    assert check_shell(command.replace("$meta", "unrelated"), exports=exports) == []
    assert exports == {key: set()}


def test_metadata_extracted_from_exported_environment():
    exports = {}
    issue = 'echo "META=$(waggle create-api-key --key-file keyfile)" >> "$GITHUB_ENV"'
    assert check_shell(issue, exports=exports) == []
    assert check_shell('echo "$META" | jq -r .raw_api_key', variables=exports["env"])
    assert check_shell('echo "$META" | jq -r .api_key_id', variables=exports["env"]) == []


def test_workflow_substitution_is_data_even_inside_shell_quotes():
    source = f"jq -r .raw_api_key <<< '{WORKFLOW_METADATA}'"
    assert check_shell(source) == []
    assert check_shell(source, variables={WORKFLOW_METADATA})
    assert check_shell(source.replace(".raw_api_key", ".api_key_id"), variables={WORKFLOW_METADATA}) == []


def test_public_field_exports_are_safe():
    exports = {}
    assert (
        check_shell(
            """meta=$(waggle create-api-key --key-file cred)
echo "ID=$(echo "$meta" | jq -r .api_key_id)" >> "$GITHUB_ENV"
echo 'LITERAL=$meta' >> "$GITHUB_ENV"
echo "FILE=$meta" >> '$GITHUB_OUTPUT'
""",
            exports=exports,
        )
        == []
    )
    assert exports == {"env": set()}
