#!/bin/sh
set -eu
# Only these validated values are substituted; nginx $variables remain intact.
: "${DOCMIND_PUBLIC_ORIGIN:?Set the browser origin explicitly}"
: "${DOCMIND_OIDC_ISSUER:?Set the canonical OIDC issuer explicitly}"
: "${DOCMIND_KEYCLOAK_ORIGIN:?Set the canonical Keycloak origin explicitly}"
export DOCMIND_EDGE_MODE=${DOCMIND_EDGE_MODE:-production}
export DOCMIND_EDGE_PORT=${DOCMIND_EDGE_PORT:-8443}
export DOCMIND_OIDC_CLIENT_ID=${DOCMIND_OIDC_CLIENT_ID:-docmind-browser}
printf '%s' "$DOCMIND_OIDC_CLIENT_ID" | grep -Eq '^[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}$' || {
  echo 'Invalid browser OIDC client ID' >&2; exit 1
}
case "$DOCMIND_EDGE_PORT" in *[!0-9]*|'') echo 'Invalid edge port' >&2; exit 1;; esac
if [ "$DOCMIND_EDGE_PORT" -lt 1024 ] || [ "$DOCMIND_EDGE_PORT" -gt 65535 ]; then
  echo 'Edge port must be in 1024..65535' >&2; exit 1
fi
# A restrictive alphabet prevents nginx/CSP directive injection via environment.
for url in "$DOCMIND_PUBLIC_ORIGIN" "$DOCMIND_OIDC_ISSUER" "$DOCMIND_KEYCLOAK_ORIGIN"; do
  case "$url" in *[!a-zA-Z0-9:/._-]*|'') echo 'Invalid release URL' >&2; exit 1;; esac
done
case "$DOCMIND_PUBLIC_ORIGIN" in */) echo 'Origin must not end with a slash' >&2; exit 1;; esac
printf '%s' "$DOCMIND_PUBLIC_ORIGIN" | grep -Eq '^https?://[a-zA-Z0-9][a-zA-Z0-9.-]*(:[0-9]{1,5})?$' || {
  echo 'Public origin must contain only a scheme, hostname and optional port' >&2; exit 1
}
printf '%s' "$DOCMIND_OIDC_ISSUER" | grep -Eq '^https?://[a-zA-Z0-9][a-zA-Z0-9.-]*(:[0-9]{1,5})?/realms/[a-zA-Z0-9_.-]+$' || {
  echo 'OIDC issuer must be a canonical Keycloak realm URL' >&2; exit 1
}
case "$DOCMIND_OIDC_ISSUER" in */.|*/..) echo 'Issuer traversal is forbidden' >&2; exit 1;; esac
printf '%s' "$DOCMIND_KEYCLOAK_ORIGIN" | grep -Eq '^https?://[a-zA-Z0-9][a-zA-Z0-9.-]*(:[0-9]{1,5})?$' || {
  echo 'Keycloak origin must contain only a scheme, hostname and optional port' >&2; exit 1
}
export DOCMIND_KEYCLOAK_HOST=$(printf '%s' "$DOCMIND_KEYCLOAK_ORIGIN" | sed -E 's#^https?://([^:/]+).*#\1#')
case "$DOCMIND_EDGE_MODE" in
  production)
    case "$DOCMIND_PUBLIC_ORIGIN" in https://*) ;; *) echo 'Production origin requires HTTPS' >&2; exit 1;; esac
    case "$DOCMIND_OIDC_ISSUER" in https://*) ;; *) echo 'Production issuer requires HTTPS' >&2; exit 1;; esac
    case "$DOCMIND_KEYCLOAK_ORIGIN" in https://*) ;; *) echo 'Production Keycloak origin requires HTTPS' >&2; exit 1;; esac
    test -s /run/docmind/tls/fullchain.pem && test -s /run/docmind/tls/privkey.pem
    export DOCMIND_LISTEN="${DOCMIND_EDGE_PORT} ssl"
    export DOCMIND_TLS_CONFIG='ssl_certificate /run/docmind/tls/fullchain.pem; ssl_certificate_key /run/docmind/tls/privkey.pem; ssl_protocols TLSv1.2 TLSv1.3;'
    export DOCMIND_HSTS='max-age=31536000'
    export DOCMIND_KEYCLOAK_UPSTREAM='https://docmind_keycloak' DOCMIND_KEYCLOAK_ADDRESS='keycloak:8443'
    export DOCMIND_KEYCLOAK_TLS='proxy_ssl_verify on; proxy_ssl_server_name on; proxy_ssl_trusted_certificate /etc/ssl/cert.pem;'
    ;;
  lab)
    case "$DOCMIND_PUBLIC_ORIGIN" in http://127.0.0.1:*) ;; *) echo 'Lab origin must be literal 127.0.0.1 HTTP' >&2; exit 1;; esac
    case "$DOCMIND_OIDC_ISSUER" in http://127.0.0.1:*) ;; *) echo 'Lab issuer must be literal 127.0.0.1 HTTP' >&2; exit 1;; esac
    export DOCMIND_LISTEN="$DOCMIND_EDGE_PORT" DOCMIND_TLS_CONFIG='' DOCMIND_HSTS=''
    export DOCMIND_KEYCLOAK_UPSTREAM='http://docmind_keycloak' DOCMIND_KEYCLOAK_ADDRESS='keycloak:8080' DOCMIND_KEYCLOAK_TLS=''
    ;;
  *) echo 'Unknown edge mode' >&2; exit 1;;
esac
export DOCMIND_ISSUER_ORIGIN=$(printf '%s' "$DOCMIND_OIDC_ISSUER" | sed -E 's#^(https?://[^/]+).*#\1#')
# Values have been validated against a JSON-safe alphabet, and no secret enters
# this public four-field document. This overrides any development file in dist.
printf '{"environment":"%s","public_origin":"%s","oidc_authority":"%s","oidc_client_id":"%s"}\n' \
  "$DOCMIND_EDGE_MODE" "$DOCMIND_PUBLIC_ORIGIN" "$DOCMIND_OIDC_ISSUER" "$DOCMIND_OIDC_CLIENT_ID" \
  > /tmp/workspace-config.json
envsubst '${DOCMIND_LISTEN} ${DOCMIND_TLS_CONFIG} ${DOCMIND_HSTS} ${DOCMIND_PUBLIC_ORIGIN} ${DOCMIND_ISSUER_ORIGIN} ${DOCMIND_KEYCLOAK_UPSTREAM} ${DOCMIND_KEYCLOAK_ADDRESS} ${DOCMIND_KEYCLOAK_TLS} ${DOCMIND_KEYCLOAK_HOST}' < /opt/docmind/nginx.conf.template > /tmp/nginx.conf
nginx -t -c /tmp/nginx.conf
exec nginx -c /tmp/nginx.conf -g 'daemon off;'
