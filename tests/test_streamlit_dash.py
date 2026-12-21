from pathlib import Path

import pytest
import requests_mock
from streamlit.testing.v1 import AppTest

# Path to the script we are testing. Anchored to this test file (not the pytest
# working directory) so AppTest.from_file resolves it reliably.
APP_PATH = str(
    Path(__file__).resolve().parent.parent / "dashboard" / "streamlit_dash.py"
)

# The endpoint the app defaults to, which the tests below mock.
DEFAULT_ENDPOINT = "http://127.0.0.1:5001/invocations"


@pytest.fixture(autouse=True)
def default_endpoint(monkeypatch):
    """Pin the dashboard to its default endpoint, whatever the shell happens to have exported.

    The app reads MOOD_ENDPOINT so a deployment can be repointed without editing code — which
    means that if you export it while working through a deployment activity, these tests
    would otherwise send their requests to an address the mock below knows nothing about,
    and CI would go red on code you never touched. Autouse, so tests added later inherit the guard.
    """
    monkeypatch.delenv("MOOD_ENDPOINT", raising=False)


# Unit Test
def test_form_initialization():
    """Verify that the form inputs are initialized with expected default values."""
    # 1. ARRANGE: Set up the initial state and dependencies
    # 2. ACT: Execute the behaviour being tested - both happen in the same line
    at = AppTest.from_file(APP_PATH).run()

    # 3. ASSERT: Verify the resulting state
    # Check widgets are initialised with the default values
    assert at.text_input(key="User ID").value == "user_001"
    assert at.number_input(key="Steps").value == 5000
    assert at.selectbox(key="Activity Level").value == "Sedentary"
    assert at.number_input(key="Sleep Hours").value == 7.0
    assert at.number_input(key="Sleep Score").value == 80
    assert at.number_input(key="Avg Heart Rate").value == 75


# Integration Test
def test_successful_prediction():
    """Verify that a successful API response triggers the success UI."""

    # 1. ARRANGE: Set up the initial state and dependencies
    at = AppTest.from_file(APP_PATH).run()

    api_url = DEFAULT_ENDPOINT
    mock_response = {"predictions": [8.5]}
    expected_message = "### Predicted Mood Score: 8.50/10"

    # 2. ACT: Execute the behaviour being tested
    # We only keep the mock open for the exact moment the app makes the network call
    with requests_mock.Mocker() as mock_api:
        mock_api.post(api_url, json=mock_response, status_code=200)

        # .click() automatically triggers a re-run of the app
        at.button(key="Predict Mood").click().run()

    # 3. ASSERT: Verify the resulting state
    # Assert statements follow a form of `assert <boolean>, <output on failure>`
    assert at.success[0].body == expected_message, (
        "Success message did not render or match expected output."
    )


# Integration Test
def test_api_server_error():
    """Verify that an API 500 error is handled gracefully."""

    # 1. ARRANGE: Set up the initial state and dependencies
    at = AppTest.from_file(APP_PATH).run()

    # 2. ACT: Execute the behaviour being tested
    # We only keep the mock open for the exact moment the app makes the network call
    with requests_mock.Mocker() as mock_api:
        mock_api.post(DEFAULT_ENDPOINT, status_code=500)
        at.button(key="Predict Mood").click().run()

    # 3. ASSERT: Verify the resulting state
    # Verify error handling
    assert "Could not connect to model" in at.error[0].value
    assert "Demo mode active" in at.info[0].value
