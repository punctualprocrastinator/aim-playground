# [glmm] container: R + lme4 + pymer4 for aim_playground.analysis.mixed (SPEC §8.3, T402).
#
# Built and run by `nox -s glmm` from a clean `git archive` of HEAD (so only committed files
# go in). By hand, from an exported tree:
#     docker build -f envs/glmm/Dockerfile -t aim-playground-glmm <tree>
#     docker run --rm aim-playground-glmm                 # the needs_r tier (ANA-012)
# Never part of the default environment; nothing here is under the stability promise.
# Base image tag UNVERIFIED until the container job has built it once (pin its digest then).
FROM mambaorg/micromamba:2.0.5

COPY --chown=$MAMBA_USER:$MAMBA_USER envs/glmm/environment.yml /tmp/environment.yml
RUN micromamba install --yes --name base --file /tmp/environment.yml \
    && micromamba clean --all --yes

# Run the remaining RUN/CMD lines inside the conda environment.
ARG MAMBA_DOCKERFILE_ACTIVATE=1
WORKDIR /home/mambauser/aim-playground
COPY --chown=$MAMBA_USER:$MAMBA_USER . .
# The package with [analysis] (pymer4 and R come from conda above) and the test tools.
RUN python -m pip install --no-cache-dir ".[analysis]" "pytest>=8.3" "pytest-timeout>=2.3" \
        "hypothesis>=6.100" \
    && python -c "import importlib.metadata as m, rpy2.robjects as ro; \
print(ro.r('R.version.string')[0], '| lme4', ro.r('as.character(packageVersion(\"lme4\"))')[0], \
'| pymer4', m.version('pymer4'), '| rpy2', m.version('rpy2'))"

# R needs a writable home for its session files; tests never write into the source tree.
ENV HOME=/home/mambauser
CMD ["python", "-m", "pytest", "-p", "no:cacheprovider", "-m", "needs_r", "--timeout=1800", "tests"]
