# The model-serving image. Continuous Delivery (.gitea/workflows/build-image.yaml) builds
# this on the runner and pushes it to the registry; your lab VM pulls and runs it with
# podman. It installs exactly the dependencies the model declares, copies the model in, then
# serves it over HTTP with `mlflow models serve` — gunicorn only (no nginx), bound to 0.0.0.0
# so the lab port map can reach it.
#
# Every line below is also a size decision. Your lab VM has a 16 GB /home holding all of
# podman's storage, and it pulls this image three times over (one per release channel), so an
# extra 300 MB here is 300 MB that has to fit there three times. The image is 764 MB, and most
# of that is the model's own scientific stack (pyarrow 135 MB, scipy 145 MB, pandas 76 MB,
# numpy 67 MB), not anything this file adds.
FROM python:3.13.5-slim

# No apt, no compiler. Every dependency in the model's requirements.txt installs from a prebuilt
# manylinux wheel, so nothing here needs to be built from source — and a compiler toolchain in a
# serving image would add ~300 MB that your lab VM has to pull and unpack. (If a future pin is
# ever published as source code only, add apt-get install build-essential here, with
# APT::Sandbox::User set to root so it can run under rootless podman.)

# MLflow writes a local tracking/trace SQLite DB at serve time — this dir must exist and be writable.
WORKDIR /opt/mlflow

# One install, and mlflow-SKINNY rather than the full distribution.
#
# `mlflow` ships the tracking server, the registry backend, the UI and the plotting stack;
# `mlflow-skinny` is the same package without them, keeping the CLI, the pyfunc scoring server and
# the FastAPI/uvicorn stack it runs on. Scoring a scikit-learn model over HTTP touches none of what
# it drops — matplotlib, fontTools, pillow, sqlalchemy, alembic, graphene, databricks-sdk, docker —
# so leaving them out saves ~200 MB that your lab VM would otherwise pull and never run.
#
# The VERSION is read out of the model's own requirements.txt rather than pinned here, so the
# artefact still governs: whatever mlflow trained the model is the mlflow that serves it. Only the
# distribution changes. Everything else installs from that same file, which is where the exact
# numpy/scipy/scikit-learn the model was pickled against are recorded.
#
# Two shapes here are load-bearing, and both come from building this image on a lab VM:
#   * requirements.txt is copied ALONE, before the model, so this layer is shared by every image
#     built from the same pinned set — three seeded models reuse one install instead of three.
#   * there is no second `pip install mlflow==<version>`. Adding one makes pip resolve numpy,
#     scipy and scikit-learn twice at different versions and uninstall the first set to install
#     the second, holding both on disk at once — enough to fill a 16 GB /home part-way
#     through a build.
# --no-cache-dir keeps ~120 MB of downloaded wheels out of the layer.
COPY model_dir/requirements.txt /tmp/model-requirements.txt
RUN set -eux; \
    ver="$(grep -oE '^mlflow==[0-9.]+' /tmp/model-requirements.txt | cut -d= -f3)"; \
    test -n "$ver"; \
    grep -v '^mlflow==' /tmp/model-requirements.txt > /tmp/rest.txt; \
    pip install --no-cache-dir "mlflow-skinny==${ver}" 'gunicorn[gevent]' -r /tmp/rest.txt; \
    rm -f /tmp/model-requirements.txt /tmp/rest.txt

# `gunicorn[gevent]` is installed above rather than by MLflow's own dependency step
# (mlflow.models.container._install_pyfunc_deps), which this file does not use: that step
# re-reads this same requirements.txt and would reinstall the full mlflow from it, undoing
# the switch to mlflow-skinny.
COPY model_dir /opt/ml/model

# `podman stop` sends SIGTERM, but `mlflow` runs as PID 1 here, and Linux ignores SIGTERM for a
# PID 1 that has not asked to receive it. Python only asks for SIGINT, so without this line every
# stop waits 10 s and ends in SIGKILL. With it, the container stops at once, exits 1 and prints
# "Aborted!". That exit code is expected, not a crash. (The 10 s wait was seen on a lab VM,
# and with this line the stop there took 0.8 s.)
STOPSIGNAL SIGINT

ENTRYPOINT ["mlflow", "models", "serve", \
            "-m", "/opt/ml/model", \
            "--host", "0.0.0.0", "--port", "8080", \
            "--env-manager", "local"]
