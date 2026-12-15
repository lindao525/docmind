#!/bin/sh
set -eu
psql --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" --set=ON_ERROR_STOP=1 --set=app_password="$DOCMIND_APP_DB_PASSWORD" <<'SQL'
SELECT format('CREATE ROLE docmind LOGIN PASSWORD %L', :'app_password') \gexec
GRANT CONNECT ON DATABASE docmind TO docmind;
GRANT USAGE, CREATE ON SCHEMA public TO docmind;
SQL
