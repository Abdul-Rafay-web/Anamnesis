"""0001_init: Hardened Anamnesis v2.0 core schema, GiST non-overlap, and append-only REVOKE.

Revision ID: 0001_init
Revises: None
Create Date: 2026-11-25
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0001_init"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # -------------------------------------------------------------------------
    # 1. Domain ENUM Types
    # -------------------------------------------------------------------------
    op.execute("CREATE TYPE user_role AS ENUM ('admin', 'clinician', 'assistant', 'coder')")
    op.execute("CREATE TYPE discipline AS ENUM ('pt', 'ot', 'slp', 'physician')")
    op.execute("CREATE TYPE code_system AS ENUM ('icd10cm', 'cpt')")
    op.execute("CREATE TYPE timed_rule AS ENUM ('cms_8_minute', 'ama_midpoint')")
    op.execute(
        "CREATE TYPE session_status AS ENUM "
        "('scheduled', 'live', 'paused', 'ended', 'finalized', 'abandoned')"
    )
    op.execute("CREATE TYPE speaker_role AS ENUM ('clinician', 'patient', 'other', 'unknown')")
    op.execute(
        "CREATE TYPE ctx_status AS ENUM "
        "('affirmed', 'negated', 'queried', 'uncertain', 'hypothetical', 'historical')"
    )
    op.execute(
        "CREATE TYPE card_status AS ENUM "
        "('proposed', 'accepted', 'declined', 'retracted', 'superseded', 'unreviewed')"
    )
    op.execute("CREATE TYPE service_status AS ENUM ('proposed', 'running', 'closed', 'voided')")
    op.execute("CREATE TYPE line_status AS ENUM ('draft', 'final', 'superseded')")

    # -------------------------------------------------------------------------
    # 2. Identity, Auth & Clinical Master Tables
    # -------------------------------------------------------------------------
    op.execute(
        """
        CREATE TABLE users (
            id            uuid PRIMARY KEY,
            email         citext NOT NULL UNIQUE,
            password_hash text NOT NULL,
            role          user_role NOT NULL,
            discipline    discipline,
            is_active     boolean NOT NULL DEFAULT true,
            created_at    timestamptz NOT NULL DEFAULT now()
        )
        """
    )

    op.execute(
        """
        CREATE TABLE refresh_tokens (
            id         uuid PRIMARY KEY,
            user_id    uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            family_id  uuid NOT NULL,
            token_hash varchar(64) NOT NULL UNIQUE,
            expires_at timestamptz NOT NULL,
            used_at    timestamptz,
            revoked_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX ix_refresh_tokens_family_id ON refresh_tokens (family_id)")
    op.execute("CREATE INDEX ix_refresh_tokens_user_id ON refresh_tokens (user_id)")

    op.execute(
        """
        CREATE TABLE payers (
            id            uuid PRIMARY KEY,
            name          text NOT NULL UNIQUE,
            timed_rule    timed_rule NOT NULL DEFAULT 'cms_8_minute',
            minute_policy text NOT NULL DEFAULT 'floor_whole_minutes',
            CONSTRAINT ck_payers_valid_minute_policy
                CHECK (minute_policy IN ('floor_whole_minutes', 'round_half_up'))
        )
        """
    )

    op.execute(
        """
        CREATE TABLE patients (
            id           uuid PRIMARY KEY,
            external_ref text NOT NULL UNIQUE,
            payer_id     uuid REFERENCES payers(id),
            created_at   timestamptz NOT NULL DEFAULT now()
        )
        """
    )

    # -------------------------------------------------------------------------
    # 3. Clean Clinical Code Catalog (varchar(16), generated TSVECTOR + GIN)
    # -------------------------------------------------------------------------
    op.execute(
        """
        CREATE OR REPLACE FUNCTION immutable_array_to_string(arr text[], sep text)
        RETURNS text
        LANGUAGE sql
        IMMUTABLE
        PARALLEL SAFE
        AS $$ SELECT array_to_string(arr, sep) $$
        """
    )
    op.execute(
        """
        CREATE TABLE codes (
            code_system  code_system NOT NULL,
            code         varchar(16) NOT NULL,
            label        text NOT NULL,
            inclusion    text[] NOT NULL DEFAULT '{}',
            parent_code  varchar(16),
            is_billable  boolean NOT NULL DEFAULT true,
            is_timed     boolean NOT NULL DEFAULT false,
            unit_minutes smallint,
            tsv          tsvector GENERATED ALWAYS AS (
                setweight(to_tsvector('english', code), 'A') ||
                setweight(to_tsvector('english', label), 'B') ||
                setweight(to_tsvector('english', immutable_array_to_string(inclusion, ' ')), 'C')
            ) STORED,
            PRIMARY KEY (code_system, code),
            CONSTRAINT ck_codes_positive_unit_minutes
                CHECK (unit_minutes IS NULL OR unit_minutes > 0),
            CONSTRAINT ck_codes_timed_requires_unit_minutes
                CHECK ((NOT is_timed) OR (unit_minutes IS NOT NULL AND unit_minutes > 0))
        )
        """
    )
    op.execute("CREATE INDEX codes_tsv ON codes USING gin (tsv)")

    op.execute(
        """
        CREATE TABLE code_embeddings (
            code_system code_system NOT NULL,
            code        varchar(16) NOT NULL,
            model_name  text NOT NULL,
            embedding   vector(768) NOT NULL,
            PRIMARY KEY (code_system, code, model_name),
            FOREIGN KEY (code_system, code) REFERENCES codes (code_system, code) ON DELETE CASCADE
        )
        """
    )
    op.execute(
        """
        CREATE INDEX code_emb_hnsw ON code_embeddings
        USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128)
        """
    )

    op.execute("CREATE TABLE code_sets (id uuid PRIMARY KEY, name text NOT NULL UNIQUE)")

    op.execute(
        """
        CREATE TABLE code_set_members (
            code_set_id uuid NOT NULL REFERENCES code_sets(id) ON DELETE CASCADE,
            code_system code_system NOT NULL,
            code        varchar(16) NOT NULL,
            PRIMARY KEY (code_set_id, code_system, code),
            FOREIGN KEY (code_system, code) REFERENCES codes (code_system, code)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE keyterm_sets (
            id          uuid PRIMARY KEY,
            code_set_id uuid NOT NULL REFERENCES code_sets(id) ON DELETE CASCADE,
            terms       text[] NOT NULL,
            CONSTRAINT ck_keyterm_sets_max_100_keyterms CHECK (cardinality(terms) <= 100)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE cui_snomed (
            cui       varchar(16) NOT NULL,
            snomed_id bigint NOT NULL,
            PRIMARY KEY (cui, snomed_id)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE snomed_icd_map (
            snomed_id    bigint NOT NULL,
            map_group    smallint NOT NULL,
            map_priority smallint NOT NULL,
            icd_code     varchar(16) NOT NULL,
            map_rule     text NOT NULL,
            PRIMARY KEY (snomed_id, map_group, map_priority)
        )
        """
    )

    # -------------------------------------------------------------------------
    # 4. Encounter Sessions, Pauses, Encrypted Segments & NLP Artifacts
    # -------------------------------------------------------------------------
    op.execute(
        """
        CREATE TABLE sessions (
            id            uuid PRIMARY KEY,
            patient_id    uuid NOT NULL REFERENCES patients(id),
            clinician_id  uuid NOT NULL REFERENCES users(id),
            payer_id      uuid REFERENCES payers(id),
            code_set_id   uuid NOT NULL REFERENCES code_sets(id),
            discipline    discipline NOT NULL,
            status        session_status NOT NULL DEFAULT 'scheduled',
            speaker_roles jsonb NOT NULL DEFAULT '{}'::jsonb,
            audio_ms      bigint NOT NULL DEFAULT 0,
            dek_wrapped   bytea,
            consent_at    timestamptz,
            started_at    timestamptz,
            ended_at      timestamptz,
            finalized_at  timestamptz,
            CONSTRAINT ck_sessions_live_requires_consent
                CHECK (status IN ('scheduled', 'abandoned') OR consent_at IS NOT NULL),
            CONSTRAINT ck_sessions_live_requires_payer
                CHECK (status IN ('scheduled', 'abandoned') OR payer_id IS NOT NULL),
            CONSTRAINT ck_sessions_non_negative_audio_ms
                CHECK (audio_ms >= 0)
        )
        """
    )
    op.execute("CREATE INDEX sessions_clinician ON sessions (clinician_id, started_at DESC)")
    op.execute(
        """
        CREATE UNIQUE INDEX one_live_session_per_clinician
        ON sessions (clinician_id)
        WHERE status IN ('live', 'paused')
        """
    )

    op.execute(
        """
        CREATE TABLE session_pauses (
            id         uuid PRIMARY KEY,
            session_id uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            start_ms   bigint NOT NULL,
            end_ms     bigint,
            CONSTRAINT ck_session_pauses_non_negative_start CHECK (start_ms >= 0),
            CONSTRAINT ck_session_pauses_valid_range CHECK (end_ms IS NULL OR end_ms > start_ms)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE segments (
            id            uuid PRIMARY KEY,
            session_id    uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            seq           integer NOT NULL,
            speaker       smallint NOT NULL,
            role          speaker_role NOT NULL DEFAULT 'unknown',
            start_ms      bigint NOT NULL,
            end_ms        bigint NOT NULL,
            text_enc      bytea NOT NULL,
            text_redacted text NOT NULL,
            asr_conf      real,
            CONSTRAINT uq_segments_session_seq UNIQUE (session_id, seq),
            CONSTRAINT ck_segments_valid_ms CHECK (start_ms >= 0 AND end_ms > start_ms)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE entities (
            id          uuid PRIMARY KEY,
            session_id  uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            segment_id  uuid NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
            char_start  integer NOT NULL,
            char_end    integer NOT NULL,
            span_text   text NOT NULL,
            entity_type text NOT NULL,
            ctx_status  ctx_status NOT NULL,
            eligible    boolean NOT NULL DEFAULT true,
            cui         varchar(16),
            CONSTRAINT ck_entities_valid_span CHECK (char_start >= 0 AND char_end > char_start)
        )
        """
    )
    op.execute("CREATE INDEX entities_session ON entities (session_id) WHERE eligible")

    op.execute(
        """
        CREATE TABLE candidates (
            id          uuid PRIMARY KEY,
            entity_id   uuid NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
            code_system code_system NOT NULL,
            code        varchar(16) NOT NULL,
            map_hit     boolean NOT NULL DEFAULT false,
            lex_rank    smallint,
            dense_rank  smallint,
            fused       real NOT NULL,
            rerank      real,
            calibrated  real,
            CONSTRAINT uq_candidates_entity_code UNIQUE (entity_id, code_system, code),
            FOREIGN KEY (code_system, code) REFERENCES codes (code_system, code)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE suggestions (
            id                  uuid PRIMARY KEY,
            session_id          uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            code_system         code_system NOT NULL,
            code                varchar(16) NOT NULL,
            confidence          real NOT NULL,
            status              card_status NOT NULL DEFAULT 'proposed',
            is_primary          boolean NOT NULL DEFAULT false,
            evidence_segment_id uuid NOT NULL REFERENCES segments(id),
            evidence_start      integer NOT NULL,
            evidence_end        integer NOT NULL,
            evidence_quote      text NOT NULL,
            created_at          timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT ck_suggestions_confidence_unit_interval
                CHECK (confidence BETWEEN 0 AND 1),
            CONSTRAINT ck_suggestions_evidence_valid_span
                CHECK (evidence_start >= 0 AND evidence_end > evidence_start),
            FOREIGN KEY (code_system, code) REFERENCES codes (code_system, code)
        )
        """
    )
    op.execute(
        """
        CREATE UNIQUE INDEX one_open_card_per_code
        ON suggestions (session_id, code_system, code)
        WHERE status IN ('proposed', 'accepted')
        """
    )
    op.execute(
        """
        CREATE UNIQUE INDEX one_primary_dx
        ON suggestions (session_id)
        WHERE is_primary AND status = 'accepted'
        """
    )

    op.execute(
        """
        CREATE TABLE suggestion_events (
            id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            suggestion_id uuid NOT NULL REFERENCES suggestions(id) ON DELETE CASCADE,
            kind          text NOT NULL,
            payload       jsonb NOT NULL DEFAULT '{}'::jsonb,
            actor_id      uuid REFERENCES users(id),
            at_ms         bigint NOT NULL,
            created_at    timestamptz NOT NULL DEFAULT now()
        )
        """
    )

    # -------------------------------------------------------------------------
    # 5. Chronometric Service Ledger (GiST Non-Overlap) & Billing Claim Lines
    # -------------------------------------------------------------------------
    op.execute(
        """
        CREATE TABLE service_segments (
            id                        uuid PRIMARY KEY,
            session_id                uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            cpt_code                  varchar(16) NOT NULL,
            code_system               code_system NOT NULL DEFAULT 'cpt',
            is_timed                  boolean NOT NULL,
            source                    text NOT NULL,
            status                    service_status NOT NULL DEFAULT 'proposed',
            start_ms                  bigint NOT NULL,
            end_ms                    bigint,
            original                  jsonb,
            edited_reason             text,
            start_evidence_segment_id uuid REFERENCES segments(id),
            CONSTRAINT ck_service_segments_code_system_is_cpt CHECK (code_system = 'cpt'),
            CONSTRAINT ck_service_segments_valid_source CHECK (source IN ('detected', 'manual')),
            CONSTRAINT ck_service_segments_non_negative_start CHECK (start_ms >= 0),
            CONSTRAINT ck_service_segments_valid_range
                CHECK (end_ms IS NULL OR end_ms > start_ms),
            FOREIGN KEY (code_system, cpt_code) REFERENCES codes (code_system, code),
            CONSTRAINT no_overlapping_timed_services EXCLUDE USING gist (
                session_id WITH =,
                int8range(start_ms, COALESCE(end_ms, 9223372036854775807), '[)') WITH &&
            ) WHERE (is_timed AND status IN ('running', 'closed'))
        )
        """
    )

    op.execute(
        """
        CREATE TABLE billing_lines (
            id            uuid PRIMARY KEY,
            session_id    uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            code_system   code_system NOT NULL DEFAULT 'cpt',
            cpt_code      varchar(16) NOT NULL,
            units         smallint NOT NULL,
            minutes       smallint NOT NULL DEFAULT 0,
            modifiers     text[] NOT NULL DEFAULT '{}',
            status        line_status NOT NULL DEFAULT 'draft',
            claim_version smallint NOT NULL DEFAULT 1,
            claim_hash    varchar(64),
            CONSTRAINT ck_billing_lines_code_system_is_cpt CHECK (code_system = 'cpt'),
            CONSTRAINT ck_billing_lines_positive_units CHECK (units > 0),
            CONSTRAINT ck_billing_lines_non_negative_minutes CHECK (minutes >= 0),
            FOREIGN KEY (code_system, cpt_code) REFERENCES codes (code_system, code)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE line_diagnoses (
            line_id     uuid NOT NULL REFERENCES billing_lines(id) ON DELETE CASCADE,
            pointer     smallint NOT NULL,
            code_system code_system NOT NULL DEFAULT 'icd10cm',
            icd_code    varchar(16) NOT NULL,
            PRIMARY KEY (line_id, pointer),
            CONSTRAINT ck_line_diagnoses_code_system_is_icd10cm CHECK (code_system = 'icd10cm'),
            CONSTRAINT ck_line_diagnoses_valid_pointer CHECK (pointer BETWEEN 1 AND 4),
            FOREIGN KEY (code_system, icd_code) REFERENCES codes (code_system, code)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE audit_log (
            id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            actor_id    uuid REFERENCES users(id),
            action      text NOT NULL,
            entity_type text NOT NULL,
            entity_id   uuid,
            payload     jsonb NOT NULL DEFAULT '{}'::jsonb,
            request_id  text,
            created_at  timestamptz NOT NULL DEFAULT now()
        )
        """
    )

    op.execute(
        """
        CREATE TABLE eval_sessions (
            id            uuid PRIMARY KEY,
            session_id    uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            split         text NOT NULL,
            gold_icd      text[] NOT NULL,
            gold_services jsonb NOT NULL,
            CONSTRAINT ck_eval_sessions_valid_split CHECK (split IN ('dev', 'test'))
        )
        """
    )

    # -------------------------------------------------------------------------
    # 6. Least-Privilege Enforcement: Append-Only Compliance Tables
    # -------------------------------------------------------------------------
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anamnesis_app') THEN
                REVOKE UPDATE, DELETE, TRUNCATE ON audit_log FROM anamnesis_app;
                REVOKE UPDATE, DELETE, TRUNCATE ON suggestion_events FROM anamnesis_app;
            END IF;
        END
        $$;
        """
    )


def downgrade() -> None:
    for table in (
        "eval_sessions",
        "audit_log",
        "line_diagnoses",
        "billing_lines",
        "service_segments",
        "suggestion_events",
        "suggestions",
        "candidates",
        "entities",
        "segments",
        "session_pauses",
        "sessions",
        "snomed_icd_map",
        "cui_snomed",
        "keyterm_sets",
        "code_set_members",
        "code_sets",
        "code_embeddings",
        "codes",
        "patients",
        "payers",
        "refresh_tokens",
        "users",
    ):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")

    for enum_name in (
        "line_status",
        "service_status",
        "card_status",
        "ctx_status",
        "speaker_role",
        "session_status",
        "timed_rule",
        "code_system",
        "discipline",
        "user_role",
    ):
        op.execute(f"DROP TYPE IF EXISTS {enum_name} CASCADE")

    op.execute("DROP FUNCTION IF EXISTS immutable_array_to_string(text[], text) CASCADE")
