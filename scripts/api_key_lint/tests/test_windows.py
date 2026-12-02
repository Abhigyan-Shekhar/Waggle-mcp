import pytest

from scripts.api_key_lint.windows import check_windows


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("waggle-mcp create-api-key", 1),
        ('Write-Host "escaped `" quote; still text"; waggle create-api-key', 1),
        ('$env:WAGGLE_API_KEY = & "waggle-mcp.exe" create-api-key --key-file k', 1),
        ("$key = (waggle create-api-key --key-file k | ConvertFrom-Json).raw_api_key", 1),
        ("$m = waggle create-api-key --key-file k\n($m | ConvertFrom-Json).raw_api_key", 2),
        ("$m = waggle create-api-key --key-file k | ConvertFrom-Json\n$m['raw_api_key']", 2),
        (r"waggle create-api-key --key-file k > C:\temp\api.key", 1),
        ("""for /f "delims=" %%K in ('waggle create-api-key') do set META=%%K""", 1),
        ("""for /f "delims=" %%K in ('waggle create-api-key --key-file k') do set "API_KEY=%%K" """, 1),
    ],
)
def test_windows_reports_caller(source, line):
    assert [n for n, message in check_windows(source) if "--key-file" in message] == [line]


@pytest.mark.parametrize(
    "source",
    [
        "waggle create-api-key --key-file k\n$key = Get-Content k -Raw",
        "$metadata = waggle create-api-key --key-file k\n($metadata | ConvertFrom-Json).api_key_id",
        "$key = (waggle create-api-key --key-file k | ConvertFrom-Json).api_key_id",
        "$m = waggle create-api-key --key-file k\n$m = Get-Content other.json | ConvertFrom-Json\n$m.raw_api_key",
        "waggle create-api-key --key-file k; (Get-Content other.json | ConvertFrom-Json).raw_api_key",
        'waggle create-api-key --key-file="C:\\A; B\\key.txt" # .raw_api_key',
        '''for /f "delims=" %%K in ('waggle create-api-key --key-file k') do set "META=%%K"''',
        "waggle create-api-key --key-file k\nset /p WAGGLE_API_KEY=<k",
    ],
)
def test_windows_allows_file_and_metadata(source):
    assert check_windows(source) == []
