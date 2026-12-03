import os

# prometheus_client picks file-backed (multiprocess) metric values when the
# PROMETHEUS_MULTIPROC_DIR key exists, even when it is empty, and then fails to
# create metrics. An empty value means "multiprocess mode off", so remove the
# key before prometheus_client is imported.
for _multiprocess_dir_env in ("PROMETHEUS_MULTIPROC_DIR", "prometheus_multiproc_dir"):
    if os.environ.get(_multiprocess_dir_env) == "":
        os.environ.pop(_multiprocess_dir_env)
del _multiprocess_dir_env
