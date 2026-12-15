#!/bin/sh
set -eu
: "${DOCMIND_KEYCLOAK_APP_DB_PASSWORD:?Keycloak database password is required}"
psql --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" --set=ON_ERROR_STOP=1 <<'SQL'
\getenv app_password DOCMIND_KEYCLOAK_APP_DB_PASSWORD
SELECT format('CREATE ROLE keycloak LOGIN PASSWORD %L', :'app_password') \gexec
GRANT CONNECT ON DATABASE keycloak TO keycloak;
GRANT USAGE, CREATE ON SCHEMA public TO keycloak;
SQL
