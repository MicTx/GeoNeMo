#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -Eeuo pipefail

# One Postgres process hosts five service domains. Each database is owned by a
# NOLOGIN role, migrations use a dedicated owner-member login, and normal
# services receive only data-plane privileges through a separate runtime login.
# The official image runs this for an empty data root. Production deployment
# also reruns it idempotently before migrations so newly introduced domains are
# provisioned without replacing an existing PostgreSQL volume.
create_service_database() {
    local domain="$1"
    local owner_variable="GEONEMO_${domain^^}_POSTGRES_OWNER"
    local migrator_user_variable="GEONEMO_${domain^^}_POSTGRES_MIGRATOR_USER"
    local migrator_password_variable="GEONEMO_${domain^^}_POSTGRES_MIGRATOR_PASSWORD"
    local runtime_user_variable="GEONEMO_${domain^^}_POSTGRES_RUNTIME_USER"
    local runtime_password_variable="GEONEMO_${domain^^}_POSTGRES_RUNTIME_PASSWORD"
    local database_variable="GEONEMO_${domain^^}_POSTGRES_DB"
    local domain_owner="${!owner_variable}"
    local migrator_user="${!migrator_user_variable}"
    local migrator_password="${!migrator_password_variable}"
    local runtime_user="${!runtime_user_variable}"
    local runtime_password="${!runtime_password_variable}"
    local domain_database="${!database_variable}"
    local schema_name="public"

    if [[ "$domain" == "catalog" || "$domain" == "telemetry" ]]; then
        schema_name="$domain"
    elif [[ "$domain" == "agents" ]]; then
        schema_name="geonemo_agents"
    elif [[ "$domain" == "tools" ]]; then
        schema_name="geonemo_tools"
    fi
    for identifier in \
        "$domain_owner" "$migrator_user" "$runtime_user" \
        "$domain_database" "$schema_name"; do
        if [[ ! "$identifier" =~ ^[a-z_][a-z0-9_]*$ ]]; then
            echo "Invalid PostgreSQL identifier for ${domain}" >&2
            return 1
        fi
    done
    if [[ -z "$migrator_password" || -z "$runtime_password" ]]; then
        echo "PostgreSQL migrator and runtime passwords must not be empty for ${domain}" >&2
        return 1
    fi

    export GEONEMO_INIT_OWNER_NAME="$domain_owner"
    export GEONEMO_INIT_MIGRATOR_NAME="$migrator_user"
    export GEONEMO_INIT_MIGRATOR_PASSWORD="$migrator_password"
    export GEONEMO_INIT_RUNTIME_NAME="$runtime_user"
    export GEONEMO_INIT_RUNTIME_PASSWORD="$runtime_password"
    export GEONEMO_INIT_DATABASE_NAME="$domain_database"
    export GEONEMO_INIT_SCHEMA_NAME="$schema_name"
    psql --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
        --set ON_ERROR_STOP=1 <<'SQL'
\getenv owner_name GEONEMO_INIT_OWNER_NAME
\getenv migrator_name GEONEMO_INIT_MIGRATOR_NAME
\getenv migrator_password GEONEMO_INIT_MIGRATOR_PASSWORD
\getenv runtime_name GEONEMO_INIT_RUNTIME_NAME
\getenv runtime_password GEONEMO_INIT_RUNTIME_PASSWORD
\getenv database_name GEONEMO_INIT_DATABASE_NAME
SELECT format(
    'CREATE ROLE %I NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION',
    :'owner_name'
)
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'owner_name')
\gexec
SELECT format(
    'CREATE ROLE %I LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION PASSWORD %L',
    :'migrator_name', :'migrator_password'
)
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'migrator_name')
\gexec
SELECT format(
    'CREATE ROLE %I LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION PASSWORD %L',
    :'runtime_name', :'runtime_password'
)
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'runtime_name')
\gexec
SELECT format('GRANT %I TO %I', :'owner_name', :'migrator_name')
\gexec
SELECT format('CREATE DATABASE %I OWNER %I', :'database_name', :'owner_name')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'database_name')
\gexec
SELECT format('ALTER DATABASE %I OWNER TO %I', :'database_name', :'owner_name')
\gexec
SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', :'database_name')
\gexec
SELECT format('GRANT CONNECT ON DATABASE %I TO %I', :'database_name', :'migrator_name')
\gexec
SELECT format('GRANT CONNECT ON DATABASE %I TO %I', :'database_name', :'runtime_name')
\gexec
SQL

    case "$domain" in
        gkb)
            psql --username "$POSTGRES_USER" --dbname "$domain_database" \
                --set ON_ERROR_STOP=1 <<'SQL'
CREATE EXTENSION IF NOT EXISTS postgis;
SQL
            ;;
        catalog)
            psql --username "$POSTGRES_USER" --dbname "$domain_database" \
                --set ON_ERROR_STOP=1 <<'SQL'
CREATE EXTENSION IF NOT EXISTS postgis;
SQL
            ;;
        telemetry|agents|tools) ;;
        *)
            echo "Unknown service database domain: ${domain}" >&2
            return 1
            ;;
    esac

    # Bootstrap only role/default privileges and the existing public schema
    # boundary. The versioned migration creates domain schemas and tables as
    # the migrator; default privileges grant runtime access as each object is
    # created. Avoid precreating catalog/telemetry schemas so verified restores
    # can recreate their archived schema without a name collision.
    psql --username "$POSTGRES_USER" --dbname "$domain_database" \
        --set ON_ERROR_STOP=1 <<'SQL'
\getenv owner_name GEONEMO_INIT_OWNER_NAME
\getenv migrator_name GEONEMO_INIT_MIGRATOR_NAME
\getenv runtime_name GEONEMO_INIT_RUNTIME_NAME
\getenv schema_name GEONEMO_INIT_SCHEMA_NAME
SELECT format('ALTER SCHEMA %I OWNER TO %I', :'schema_name', :'owner_name')
WHERE :'schema_name' = 'public'
\gexec
SELECT format('REVOKE CREATE ON SCHEMA %I FROM PUBLIC', :'schema_name')
WHERE :'schema_name' = 'public'
\gexec
SELECT format('REVOKE CREATE ON SCHEMA %I FROM %I', :'schema_name', :'runtime_name')
WHERE :'schema_name' = 'public'
\gexec
SELECT format('GRANT USAGE ON SCHEMA %I TO %I', :'schema_name', :'runtime_name')
WHERE :'schema_name' = 'public'
\gexec
SELECT format(
    'ALTER DEFAULT PRIVILEGES FOR ROLE %I GRANT USAGE ON SCHEMAS TO %I',
    :'migrator_name', :'runtime_name'
)
\gexec
SELECT format(
    'ALTER DEFAULT PRIVILEGES FOR ROLE %I GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO %I',
    :'migrator_name', :'runtime_name'
)
\gexec
SELECT format(
    'ALTER DEFAULT PRIVILEGES FOR ROLE %I GRANT USAGE, SELECT ON SEQUENCES TO %I',
    :'migrator_name', :'runtime_name'
)
\gexec
SQL
}

# The access records' own login (decision P217). It lives in the agents database beside
# the agent service's tables, so this creates the login only: core's access migration
# grants it the access records table and nothing else. An environment that names no
# password has no such login, and its processes read the access records as before.
create_access_login() {
    local login_name="${GEONEMO_ACCESS_POSTGRES_RUNTIME_USER:-geonemo_access_runtime}"
    local login_password="${GEONEMO_ACCESS_POSTGRES_RUNTIME_PASSWORD:-}"
    if [[ -z "$login_password" ]]; then
        echo "No access records login: GEONEMO_ACCESS_POSTGRES_RUNTIME_PASSWORD is unset"
        return 0
    fi
    if [[ ! "$login_name" =~ ^[a-z_][a-z0-9_]*$ ]]; then
        echo "Invalid PostgreSQL identifier for the access records login" >&2
        return 1
    fi
    export GEONEMO_INIT_ACCESS_NAME="$login_name"
    export GEONEMO_INIT_ACCESS_PASSWORD="$login_password"
    psql --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
        --set ON_ERROR_STOP=1 <<'SQL'
\getenv login_name GEONEMO_INIT_ACCESS_NAME
\getenv login_password GEONEMO_INIT_ACCESS_PASSWORD
SELECT format(
    'CREATE ROLE %I LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION PASSWORD %L',
    :'login_name', :'login_password'
)
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'login_name')
\gexec
SQL
}

create_service_database gkb
create_service_database catalog
create_service_database telemetry
create_service_database agents
create_service_database tools
create_access_login
unset \
    GEONEMO_INIT_OWNER_NAME GEONEMO_INIT_MIGRATOR_NAME \
    GEONEMO_INIT_MIGRATOR_PASSWORD GEONEMO_INIT_RUNTIME_NAME \
    GEONEMO_INIT_RUNTIME_PASSWORD GEONEMO_INIT_DATABASE_NAME \
    GEONEMO_INIT_SCHEMA_NAME GEONEMO_INIT_ACCESS_NAME GEONEMO_INIT_ACCESS_PASSWORD
