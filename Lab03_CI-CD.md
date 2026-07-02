

## Page 1
## LAB 03
Unit Testing & CI/CD

## 1. Overview
- Write unit tests for the feature-engineering function and the request schema.
- Use pytest essentials: assertions, fixtures, and parametrize.
- Configure pytest so the project imports cleanly from any entry point.
- Install and register a self-hosted GitHub Actions runner on your own machine.
- Author a CI workflow that runs the unit tests automatically on every push.
1.1 What you will build

Figure 1 — Unit tests check the small pieces of the service; CI runs them on every push via a self-hosted
runner.
By the end you will have two things working together:
- Unit tests — fast checks on the feature-engineering function (add_features) and the request
schema (IrisFeatures).
- Continuous Integration — a workflow that runs those tests on every push, executed on a
self-hosted runner on your own machine.
## 1.2 Prerequisites
## • Lab 1 + Lab 2
- Python 3.10+ with pip, plus git and a GitHub account.
- A repository you are allowed to make private (required for the self-hosted runner).
add_features()
Feature engineering
IrisFeatures
Request schema
UNIT TEST (pytest)
CI –runs pyteston pushes (self-hosted)

## Page 2
1.3 Project structure
lab03 /
├── src/
│   ├── data.py            # load_raw()  (sklearn columns + species)
│   └── features.py        # add_features()  (from Lab 02)
├── api/
│   └── main.py            # FastAPI: /health, /predict, IrisFeatures
├── train.py               # Pipeline(StandardScaler, RandomForest) -> model.joblib
├── tests/
│   ├── test_features.py   # UNIT - feature engineering
│   └── test_schema.py     # UNIT - request schema
├── .github/workflows/ci.yml   # runs-on: self-hosted
├── pytest.ini             # pythonpath = .
├── requirements.txt
└── requirements-dev.txt

- Environment setup
2.1 Install pytest
Unit tests need only one tool. Install it and record it in requirements-dev.txt:
pip install pytest==8.2.0

# requirements-dev.txt
pytest==8.2.0
2.2 Create the tests/ folder
Keep tests in one folder so pytest discovers them automatically:
tests/
├── test_features.py     # feature engineering
└── test_schema.py       # request schema
2.3 Configure pytest
A  small pytest.ini at  the  project  root  keeps  test  runs  reproducible.  The  key  line  is
pythonpath = ., which puts the project root on the import path so from src... and from
api... resolve no matter how pytest is launched:
## [pytest]
testpaths = tests
python_files = test_*.py
pythonpath = .

WHY pythonpath MATTERS
Without it, running the bare pytest command can fail to import src or api, because pytest only
adds the tests/ folder to the path. Setting pythonpath = . fixes this for both pytest and python -
m pytest, including the CI run later.

Make sure that:
- tests/ folder exists with the two test files.
- pytest.ini is at the project root with pythonpath = .

## Page 3
- Running pytest --collect-only lists your tests without import errors.

- pytest
Three ideas cover everything in this lab: a test is a function that asserts, fixtures provide reusable
setup, and parametrize repeats one test over many inputs.
3.1 A test is a function that asserts
Any function named test_* is a test. It passes if every assert holds and no exception escapes:
def test_addition():
assert 1 + 1 == 2
3.2 Fixtures provide reusable setup
A fixture is a function that builds something a test needs; name it as a parameter and pytest
passes the value in:
import pytest


## @pytest.fixture
def sample_row():
return {"sepal length (cm)": 5.0, "sepal width (cm)": 3.0,
"petal length (cm)": 1.5, "petal width (cm)": 0.2}


def test_uses_fixture(sample_row):
assert sample_row["petal length (cm)"] == 1.5
3.3 Parametrize to cover many cases
Run the same test body over several inputs without copy-paste:
import pytest


## @pytest.mark.parametrize("value", [2.0, 3.5, 6.9])
def test_positive(value):
assert value > 0
3.4 Run it
pytest -v            # verbose: one line per test
pytest tests/test_features.py -v     # one file
pytest -k schema -v                  # only tests whose name contains 'schema'
A green run ends with a line like:
===================== 8 passed in 2.4s =====================

- Unit tests
Unit tests check the smallest pieces in isolation — fast, no network, no model. We target two
things:   the   feature-engineering   function add_features and   the   request   schema
IrisFeatures.

## Page 4
4.1 Test feature engineering
tests/test_features.py confirms add_features creates the right columns, computes the right
values, leaves its input unchanged, and works on a batch of rows:
import pandas as pd

from src.features import add_features

## ROW = {
"sepal length (cm)": 5.0,
"sepal width (cm)": 3.0,
"petal length (cm)": 1.5,
"petal width (cm)": 0.2,
## }


def test_add_features_creates_columns():
out = add_features(pd.DataFrame([ROW]))
assert "petal_area" in out.columns
assert "sepal_petal_ratio" in out.columns


def test_add_features_computes_correct_values():
out = add_features(pd.DataFrame([ROW]))
assert out.loc[0, "petal_area"] == 1.5 * 0.2
assert out.loc[0, "sepal_petal_ratio"] == 5.0 / (1.5 + 1e-6)


def test_add_features_does_not_mutate_input():
df = pd.DataFrame([ROW])
add_features(df)
assert "petal_area" not in df.columns


def test_add_features_preserves_row_count():
df = pd.DataFrame([ROW, ROW, ROW])
out = add_features(df)
assert len(out) == 3
assert "petal_area" in out.columns

The no-mutation test matters more than it looks: a function that silently changes its input is a
classic source of train/serve bugs. Because add_features calls .copy(), the original frame is
left untouched.
4.2 Test input validation
tests/test_schema.py confirms the Pydantic model accepts valid input, coerces sensible types,
and rejects bad input. Note the @parametrize feeding two broken payloads through one test:
import pytest
from pydantic import ValidationError

from api.main import IrisFeatures



## Page 5
def test_valid_payload_is_accepted():
f = IrisFeatures(sepal_length=5.1, sepal_width=3.5,
petal_length=1.4, petal_width=0.2)
assert f.petal_length == 1.4


def test_integer_inputs_are_coerced_to_float():
f = IrisFeatures(sepal_length=5, sepal_width=3,
petal_length=1, petal_width=0)
assert isinstance(f.sepal_length, float)
assert f.sepal_length == 5.0


## @pytest.mark.parametrize("bad_payload", [
## {"sepal_length": "not-a-number", "sepal_width": 3.5,
## "petal_length": 1.4, "petal_width": 0.2},
## {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4},
## ])
def test_invalid_payload_is_rejected(bad_payload):
with pytest.raises(ValidationError):
IrisFeatures(**bad_payload)
4.3 Run the unit tests
pytest -v
All  eight  unit  tests  should  pass  (four  feature  tests,  four  schema  tests  including  the  two
parametrized cases).

- CI with a self-hosted runner
Running  tests  by  hand  is  easy  to  forget.  Continuous  Integration  makes  the  unit  tests  run
automatically on every push. In this lab the job runs on a self-hosted runner: a small agent you
install on your own machine that picks up jobs from GitHub and executes them locally.

Figure 2 — GitHub schedules the job; your local runner agent checks out the code and runs pytest, then
reports the result back as a status check.
Git push/pull
request
Actions schedules
job
Status check (green)
Runner agent
run.sh/ svc
Checkout + pip
install
pytest–v
(4 test types)
GitHub (cloud)
Job dispatched to local runner
Report results
Lab PC (self-hosted runner)

## Page 6
5.1 GitHub-hosted vs self-hosted
Aspect GitHub-hosted runner Self-hosted runner
Where it runs A fresh VM in GitHub's cloud laptop or lab PC
Setup None Install and register an agent once
Local tools Only what you install each run Your Docker, data, environment —
already installed
Cost / minutes Limited free minutes your hardware
Best for Public, stateless builds local deploy
We use a self-hosted runner because the later labs deploy and monitor services locally; running
CI on the same machine keeps everything consistent and uses no GitHub minutes.
5.2 Make the repository private
## NOTE*: NEVER ATTACH A SELF-HOSTED RUNNER TO A PUBLIC REPO
On a public repo, anyone can open a pull request whose workflow runs on your runner — i.e.
run arbitrary code on your machine. Always keep the repository private when using a self-
hosted runner.
Create a new private repo on GitHub, then push your starter to it:
git init
git add .
git commit -m "Lab 03: unit tests + CI"
git branch -M main
git remote add origin https://github.com/<you>/<your-private-repo>.git
git push -u origin main
5.3 Register the runner
On your repo page go to Settings → Actions → Runners → New self-hosted runner.
Choose your operating system; GitHub then shows the exact download and config commands,
including a one-time registration token. Use the commands from your own page — the examples
below show the shape of them.
Windows (PowerShell)
mkdir actions-runner; cd actions-runner
# download the runner package (URL/version shown on your GitHub page)
Invoke-WebRequest -Uri <runner-url> -OutFile actions-runner.zip
Expand-Archive actions-runner.zip -DestinationPath .

# configure against your repo (token is shown on the GitHub page)
./config.cmd --url https://github.com/<you>/<repo> --token <TOKEN>

# start listening for jobs
## ./run.cmd
Linux / macOS
mkdir actions-runner && cd actions-runner
curl -o actions-runner.tar.gz -L <runner-url>
tar xzf actions-runner.tar.gz

./config.sh --url https://github.com/<you>/<repo> --token <TOKEN>
## ./run.sh


## Page 7
## TOKEN
The registration token is generated by GitHub and shown on the runner page; it expires after
a short time. Always copy the live command from your repository rather than reusing an old
token.
5.4 Keep it running (optional: install as a service)
./run.sh (or run.cmd) only runs while the terminal is open. To keep the runner available in the
background, install it as a service:
# Linux / macOS
sudo ./svc.sh install
sudo ./svc.sh start

# Windows: the configure step can offer to run as a service,
# or use:  ./svc.cmd install  then  ./svc.cmd start
5.5 The workflow file
Create .github/workflows/ci.yml. The key line is runs-on: self-hosted, which sends
the job to your runner instead of GitHub's cloud:
name: CI

on:
push:
branches: [ main ] # or master
pull_request:
branches: [ main ] # or master

jobs:
test:
runs-on: self-hosted          # <-- run on YOUR machine
steps:
- name: Check out the code
uses: actions/checkout@v4

- name: Install dependencies
run: |
python -m pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt

- name: Run the unit tests
run: pytest -v

## PYTHON ON A SELF-HOSTED RUNNER
On a self-hosted runner there is no fresh VM — the job uses whatever is on the machine.
Make sure python and pip are on PATH (the same environment you used in Labs 1–2). You
usually do not need actions/setup-python.
5.6 Trigger and watch
Commit and push any change to main, then watch it run:
git add .github/workflows/ci.yml
git commit -m "Add CI workflow on self-hosted runner"

## Page 8
git push
Open the Actions tab on GitHub. Your job appears, is picked up by your local runner (you will
see live logs in the terminal running the runner), and finishes with a green check. In Settings
→ Actions → Runners the runner shows Active while running and Idle when done.

## 6. Submission
- Source code
- A tests/ folder with the two unit-test files passing locally.
- A .github/workflows/ci.yml using runs-on: self-hosted