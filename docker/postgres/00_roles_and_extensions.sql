-- =============================================================================
-- Anamnesis Phase 0: Least-Privilege Roles & Required PostgreSQL Extensions
-- =============================================================================
-- Executed automatically on initial container boot by /docker-entrypoint-initdb.d
-- Eliminates the "Superuser Illusion":
--   1. anamnesis_owner : Runs Alembic DDL migrations ONLY.
--   2. anamnesis_app   : Used by FastAPI, Gateway, NLP Workers, and Jobs.
--                        NOSUPERUSER + NOBYPASSRLS guarantees REVOKE UPDATE,
--                        DELETE ON audit_log is physically enforced by Postgres.
-- =============================================================================

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anamnesis_owner') THEN
        CREATE ROLE anamnesis_owner LOGIN PASSWORD 'owner_dev_pw'
            NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT;
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anamnesis_app') THEN
        CREATE ROLE anamnesis_app LOGIN PASSWORD 'app_dev_pw'
            NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS INHERIT;
    END IF;
END
$$;

GRANT CONNECT, TEMPORARY ON DATABASE anamnesis TO anamnesis_owner, anamnesis_app;

-- Required extensions for Anamnesis v2.0 (vector >= 0.8.0, citext, pgcrypto, btree_gist)
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS citext;
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS btree_gist;

-- Schema ownership & default least-privilege grants
GRANT USAGE, CREATE ON SCHEMA public TO anamnesis_owner;
GRANT USAGE ON SCHEMA public TO anamnesis_app;

ALTER DEFAULT PRIVILEGES FOR ROLE anamnesis_owner IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO anamnesis_app;

ALTER DEFAULT PRIVILEGES FOR ROLE anamnesis_owner IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO anamnesis_app;

