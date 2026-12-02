#!/usr/bin/env bash
# Local experimental PKI and credentials (never committed; deployment/secrets is git-ignored).
# RFC 5280 profile accepted by strict verifiers (Python >= 3.13 VERIFY_X509_STRICT):
#   CA: basicConstraints=critical,CA:TRUE; keyUsage=critical,keyCertSign,cRLSign; SKI
#   leaf: basicConstraints=CA:FALSE; keyUsage=critical,digitalSignature,keyEncipherment; EKU; SAN; AKI
# Usage: deployment/gen_secrets.sh [--force] [extra client names...]
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)/secrets"; mkdir -p "$D"; cd "$D"
FORCE=0; [ "${1:-}" = "--force" ] && { FORCE=1; shift; }
[ -f PKI_PROFILE_V3 ] || FORCE=1            # regenerate: V3 adds the 5GC SBI address (10.55.0.40) to the manager SAN
if [ "$FORCE" = 1 ] || [ ! -f ca.key ]; then
  cat > ca.ext <<'EOF'
[v3_ca]
basicConstraints=critical,CA:TRUE
keyUsage=critical,keyCertSign,cRLSign
subjectKeyIdentifier=hash
EOF
  openssl req -x509 -newkey rsa:3072 -nodes -keyout ca.key -out ca.crt -days 30 \
    -subj "/CN=nwdaf-aiaas-experimental-ca" -config <(printf "[req]\ndistinguished_name=dn\n[dn]\n"; cat ca.ext) -extensions v3_ca 2>/dev/null
  rm -f ca.ext
fi
cert() {  # name, SAN
  [ "$FORCE" = 0 ] && [ -f "$1.crt" ] && return
  openssl req -newkey rsa:2048 -nodes -keyout "$1.key" -out "$1.csr" -subj "/CN=$1" 2>/dev/null
  printf "basicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth,clientAuth\nsubjectAltName=%s\nauthorityKeyIdentifier=keyid\nsubjectKeyIdentifier=hash\n" "$2" > "$1.ext"
  openssl x509 -req -in "$1.csr" -CA ca.crt -CAkey ca.key -CAcreateserial -out "$1.crt" -days 30 -extfile "$1.ext" 2>/dev/null
  rm -f "$1.csr" "$1.ext"
}
cert nwdaf-aiaas "DNS:nwdaf-aiaas,DNS:localhost,IP:127.0.0.1,IP:10.55.0.40"
cert runner "DNS:runner"
cert dee "DNS:dee"                       # client certificate shared by DEE containers (identity is bound by token subject)
cert infer-remote "DNS:infer-remote,DNS:localhost"
for n in "$@"; do cert "$n" "DNS:$n"; done
[ -f jwt_secret ] || openssl rand -hex 32 > jwt_secret
[ -f client_secret ] || openssl rand -hex 24 > client_secret
rm -f PKI_PROFILE_V2; touch PKI_PROFILE_V3
chmod 644 *.crt jwt_secret client_secret *.key   # read by the non-root container users of this testbed
echo "secrets in $D"
