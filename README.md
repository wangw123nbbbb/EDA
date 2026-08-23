# Coverage-Directed Test Generation

This repository is the local development scaffold for the EDA challenge.

## Current status

The repository currently contains a format-safe `InferenceInterface` scaffold.
It reads the DUT and covergroup paths, infers the action dimension from the
specification, validates the coverage vector, and returns a deterministic zero
action. The zero action is not a competition algorithm; it will be replaced
after the organizer publishes the DUT package and Docker base image.

## Local checks

Activate the project environment and run:

```bash
python -m pytest -q
python scripts/smoke_test.py
```

Build and run the current generic smoke-test image:

```bash
docker build -t eda-inference:smoke .
docker run --rm eda-inference:smoke
```

When the organizer provides the official base image, build with:

```bash
docker build --build-arg BASE_IMAGE=<organizer-base-image> -t eda-inference:dev .
```

Do not treat the fixture files under `tests/fixtures/` as real DUT inputs.
