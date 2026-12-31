#!/usr/bin/env bash
# Generate a local-only CA and server certificate for Super Vision AI (Phase 14).
#
# - CA key/cert live only under the output directory (default /mnt/supervision-ai/certs).
# - The server certificate has SAN entries for the LAN IP(s), 127.0.0.1 and localhost.
# - Re-running reuses the CA (so the Android APK keeps trusting it) and re-issues the
#   server certificate for the current SAN list. Use --force-ca only to start over
#   (then copy the new CA PEM and rebuild the Android APK).
# - Only the public CA certificate is copied into android-app/app/src/main/res/raw/.
#   Private keys are never printed or copied into the repository.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="${SUPERVISION_DATA_DIR:-/mnt/supervision-ai}/certs"
LAN_IPS=()
DNS_NAMES=()
FORCE_CA=0
ANDROID_PEM="$PROJECT_ROOT/android-app/app/src/main/res/raw/supervision_local_ca.pem"
CA_DAYS=3650
LEAF_DAYS=825

usage() {
  cat <<'EOF'
Usage: scripts/generate_tls_certs.sh [options]

Options:
  --out-dir DIR       Output directory (default: $SUPERVISION_DATA_DIR/certs or /mnt/supervision-ai/certs)
  --lan-ip IP         Add an IPv4/IPv6 SAN entry (repeatable; default: auto-detect local IPv4s)
  --dns NAME          Add a DNS SAN entry (repeatable; localhost/hostname always included)
  --force-ca          Regenerate the local CA (requires rebuilding the Android APK)
  --android-pem PATH  Where to copy the public CA PEM (default: app/src/main/res/raw/supervision_local_ca.pem)
  --no-android        Do not copy the CA PEM into the Android app resources
  -h, --help          Show this help
EOF
}

COPY_ANDROID=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --lan-ip) LAN_IPS+=("$2"); shift 2 ;;
    --dns) DNS_NAMES+=("$2"); shift 2 ;;
    --force-ca) FORCE_CA=1; shift ;;
    --android-pem) ANDROID_PEM="$2"; shift 2 ;;
    --no-android) COPY_ANDROID=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v openssl >/dev/null 2>&1 || { echo "openssl is required" >&2; exit 2; }

if [[ ${#LAN_IPS[@]} -eq 0 ]]; then
  while read -r ip; do
    [[ -z "$ip" ]] && continue
    [[ "$ip" == 127.* ]] && continue
    LAN_IPS+=("$ip")
  done < <(hostname -I 2>/dev/null | tr ' ' '\n')
fi
if [[ ${#LAN_IPS[@]} -eq 0 ]]; then
  echo "Could not auto-detect a LAN IP; pass --lan-ip <PC-LAN-IP>" >&2
  exit 2
fi

SAN_PARTS=("IP:127.0.0.1" "DNS:localhost")
HOST_NAME="$(hostname 2>/dev/null || true)"
if [[ -n "$HOST_NAME" && "$HOST_NAME" != "localhost" ]]; then
  SAN_PARTS+=("DNS:$HOST_NAME")
fi
for ip in "${LAN_IPS[@]}"; do
  SAN_PARTS+=("IP:$ip")
done
for name in "${DNS_NAMES[@]}"; do
  SAN_PARTS+=("DNS:$name")
done
SAN="$(IFS=,; echo "${SAN_PARTS[*]}")"

mkdir -p "$OUT_DIR"
chmod 700 "$OUT_DIR"
CA_KEY="$OUT_DIR/ca.key"
CA_CERT="$OUT_DIR/ca.crt"
SERVER_KEY="$OUT_DIR/server.key"
SERVER_CERT="$OUT_DIR/server.crt"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [[ "$FORCE_CA" -eq 1 || ! -f "$CA_CERT" || ! -f "$CA_KEY" ]]; then
  if [[ -f "$CA_CERT" || -f "$CA_KEY" ]]; then
    echo "Incomplete CA files in $OUT_DIR; pass --force-ca to regenerate both." >&2
    exit 2
  fi
  echo "Generating local CA in $OUT_DIR ..."
  umask 077
  openssl genrsa -out "$CA_KEY" 3072 >/dev/null 2>&1
  openssl req -x509 -new -key "$CA_KEY" -sha256 -days "$CA_DAYS" \
    -subj "/CN=Super Vision AI Local CA/O=Super Vision AI" \
    -addext "basicConstraints=critical,CA:TRUE,pathlen:0" \
    -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -out "$CA_CERT" >/dev/null 2>&1
  chmod 600 "$CA_KEY"
  chmod 644 "$CA_CERT"
elif [[ ! -s "$CA_CERT" || ! -s "$CA_KEY" ]]; then
  echo "CA cert/key is empty in $OUT_DIR; refusing to continue." >&2
  exit 2
fi

echo "Issuing server certificate for SAN: $SAN"
umask 077
openssl genrsa -out "$SERVER_KEY" 2048 >/dev/null 2>&1
openssl req -new -key "$SERVER_KEY" \
  -subj "/CN=supervision-ai-local/O=Super Vision AI" -out "$TMP_DIR/server.csr" >/dev/null 2>&1
cat > "$TMP_DIR/server.ext" <<EOF
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=$SAN
EOF
openssl x509 -req -in "$TMP_DIR/server.csr" -CA "$CA_CERT" -CAkey "$CA_KEY" \
  -CAcreateserial -CAserial "$TMP_DIR/ca.srl" -out "$SERVER_CERT" -days "$LEAF_DAYS" \
  -sha256 -extfile "$TMP_DIR/server.ext" >/dev/null 2>&1
chmod 600 "$SERVER_KEY"
chmod 644 "$SERVER_CERT"

openssl verify -CAfile "$CA_CERT" "$SERVER_CERT" >/dev/null
if [[ "$COPY_ANDROID" -eq 1 ]]; then
  mkdir -p "$(dirname "$ANDROID_PEM")"
  cp "$CA_CERT" "$ANDROID_PEM"
  chmod 644 "$ANDROID_PEM"
  echo "Copied public CA certificate to $ANDROID_PEM"
fi

echo "TLS files ready under $OUT_DIR:"
echo "  CA cert:     $CA_CERT"
echo "  server cert: $SERVER_CERT"
echo "  server key:  $SERVER_KEY (mode 600)"
echo "Certificate details:"
openssl x509 -in "$SERVER_CERT" -noout -subject -issuer -dates -ext subjectAltName | sed 's/^/  /'
echo "Set in .env:"
echo "  SUPERVISION_SSL_CERTFILE=$SERVER_CERT"
echo "  SUPERVISION_SSL_KEYFILE=$SERVER_KEY"
