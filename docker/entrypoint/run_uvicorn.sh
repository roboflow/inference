#!/bin/sh
# Wrapper that launches uvicorn with optional HTTPS flags driven by env vars.
#
# Usage: run_uvicorn.sh <app_module:attribute> [extra uvicorn args...]
#
# Recognised env vars:
#   HOST, PORT, NUM_WORKERS  - standard uvicorn options
#   ENABLE_HTTPS             - "true"/"1"/"yes" enables HTTPS
#   SSL_CERTFILE             - path to PEM cert (required when HTTPS enabled)
#   SSL_KEYFILE              - path to PEM key  (required when HTTPS enabled)
#   SSL_KEYFILE_PASSWORD     - optional key passphrase
#   SSL_CA_CERTS             - optional CA bundle for client cert verification
#   PROMETHEUS_MULTIPROC_DIR - folder where every worker writes its Prometheus
#                              metrics, so /metrics adds them up. Defaults to
#                              /tmp/inference-prometheus-multiproc; set it to an
#                              empty value to turn multiprocess mode off.
#
# Any extra arguments are forwarded verbatim to uvicorn.
set -e

APP="$1"
if [ -z "$APP" ]; then
    echo "run_uvicorn.sh: missing required app module argument" >&2
    exit 64
fi
shift

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-9001}"
NUM_WORKERS="${NUM_WORKERS:-1}"

is_truthy() {
    case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')" in
        1|true|t|yes|y) return 0 ;;
        *) return 1 ;;
    esac
}

SSL_CERTFILE="${SSL_CERTFILE:-/etc/inference/certs/server.crt}"
SSL_KEYFILE="${SSL_KEYFILE:-/etc/inference/certs/server.key}"

if is_truthy "$ENABLE_HTTPS"; then
    if [ ! -r "$SSL_CERTFILE" ] || [ ! -r "$SSL_KEYFILE" ]; then
        echo "run_uvicorn.sh: ENABLE_HTTPS is set but SSL_CERTFILE ($SSL_CERTFILE) and SSL_KEYFILE ($SSL_KEYFILE) must both be readable" >&2
        exit 78
    fi
    set -- --ssl-certfile "$SSL_CERTFILE" --ssl-keyfile "$SSL_KEYFILE" "$@"
    if [ -n "$SSL_KEYFILE_PASSWORD" ]; then
        set -- --ssl-keyfile-password "$SSL_KEYFILE_PASSWORD" "$@"
    fi
    if [ -n "$SSL_CA_CERTS" ]; then
        set -- --ssl-ca-certs "$SSL_CA_CERTS" --ssl-cert-reqs 2 "$@"
    fi
fi

# Prometheus multiprocess mode. Each uvicorn worker is a separate process with
# its own metric values; with this folder set, every worker writes its values
# there and /metrics adds them up. Files left by a previous run are deleted, so
# their values are not counted again. Only the file names prometheus_client
# writes ({counter,gauge_<mode>,histogram,summary}_<pid>.db) are deleted, so
# other files in a shared folder are left alone.
if [ -z "${PROMETHEUS_MULTIPROC_DIR+set}" ]; then
    PROMETHEUS_MULTIPROC_DIR="/tmp/inference-prometheus-multiproc"
fi
if [ -n "$PROMETHEUS_MULTIPROC_DIR" ]; then
    if mkdir -p "$PROMETHEUS_MULTIPROC_DIR" 2>/dev/null && [ -w "$PROMETHEUS_MULTIPROC_DIR" ]; then
        find "$PROMETHEUS_MULTIPROC_DIR" -maxdepth 1 -type f \
            \( -name 'counter_[0-9]*.db' -o -name 'gauge_*_[0-9]*.db' \
            -o -name 'histogram_[0-9]*.db' -o -name 'summary_[0-9]*.db' \) -delete
        export PROMETHEUS_MULTIPROC_DIR
    else
        echo "run_uvicorn.sh: PROMETHEUS_MULTIPROC_DIR ($PROMETHEUS_MULTIPROC_DIR) is not writable; metrics will report one worker per scrape" >&2
        unset PROMETHEUS_MULTIPROC_DIR
    fi
else
    unset PROMETHEUS_MULTIPROC_DIR
fi

if command -v uvicorn >/dev/null 2>&1; then
    set -- uvicorn "$APP" --workers "$NUM_WORKERS" --host "$HOST" --port "$PORT" "$@"
else
    set -- python3 -m uvicorn "$APP" --workers "$NUM_WORKERS" --host "$HOST" --port "$PORT" "$@"
fi
exec "$@"
