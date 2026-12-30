#!/bin/sh
# Deployments can replace the image PATH. Keep the server and its children
# on the Python runtime where the image installed its dependencies.
export PATH="/opt/venv/bin:$PATH"
exec "$@"
