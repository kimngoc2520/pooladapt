-- F7.5D: run once in neondb as neondb_owner. Never run from request handlers.
BEGIN;
DO $$
BEGIN
  IF current_database() <> 'neondb' OR current_user <> 'neondb_owner' THEN
    RAISE EXCEPTION 'PoolAdapt migration requires neondb/neondb_owner';
  END IF;
  IF EXISTS (SELECT 1 FROM pg_tables WHERE schemaname = 'pooladapt')
     AND to_regclass('pooladapt.schema_version') IS NULL THEN
    RAISE EXCEPTION 'Unversioned existing PoolAdapt schema; inspect before migration';
  END IF;
END $$;
CREATE SCHEMA IF NOT EXISTS pooladapt AUTHORIZATION neondb_owner;
CREATE TABLE IF NOT EXISTS pooladapt.schema_version (
  version integer PRIMARY KEY CHECK (version = 1),
  installed_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
INSERT INTO pooladapt.schema_version(version) VALUES (1) ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS pooladapt.runtime_state (
  name text PRIMARY KEY,
  payload jsonb NOT NULL CHECK (pg_column_size(payload) <= 8388608),
  updated_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE IF NOT EXISTS pooladapt.allowance (
  scope text NOT NULL, name text NOT NULL, value numeric NOT NULL CHECK (value >= 0),
  PRIMARY KEY (scope, name)
);
CREATE TABLE IF NOT EXISTS pooladapt.dispatch (
  scope text NOT NULL, id text NOT NULL CHECK (id ~ '^[a-f0-9]{32}$'),
  PRIMARY KEY (scope, id)
);
CREATE TABLE IF NOT EXISTS pooladapt.executions (
  sequence bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  id text NOT NULL UNIQUE CHECK (id ~ '^[a-f0-9]{32}$'),
  principal text NOT NULL CHECK (length(principal) BETWEEN 1 AND 128),
  client_id text CHECK (client_id ~ '^[a-f0-9]{32}$'),
  trace_id text UNIQUE CHECK (trace_id ~ '^[a-f0-9]{32}$'),
  dataset text NOT NULL, strategy text NOT NULL,
  owner text NOT NULL,
  status text NOT NULL CHECK (status IN ('reserved','completed','unknown','legacy')),
  ce_reserved integer NOT NULL CHECK (ce_reserved >= 0),
  ce_actual integer CHECK (ce_actual BETWEEN 0 AND ce_reserved),
  scopes jsonb NOT NULL DEFAULT '[]',
  details jsonb NOT NULL DEFAULT '{}' CHECK (pg_column_size(details) <= 8388608),
  created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  finalized_at timestamptz,
  UNIQUE (principal, client_id)
);
CREATE INDEX IF NOT EXISTS executions_principal_sequence ON pooladapt.executions(principal, sequence DESC);
CREATE INDEX IF NOT EXISTS executions_principal_created ON pooladapt.executions(principal, created_at DESC);
CREATE INDEX IF NOT EXISTS executions_principal_strategy ON pooladapt.executions(principal, strategy, sequence DESC);
-- Shape fingerprint prevents silently adopting a partially incompatible installation.
DO $$
DECLARE actual text[];
BEGIN
 SELECT array_agg(column_name::text ORDER BY ordinal_position) INTO actual
 FROM information_schema.columns WHERE table_schema='pooladapt' AND table_name='executions';
 IF actual <> ARRAY['sequence','id','principal','client_id','trace_id','dataset','strategy','owner','status','ce_reserved','ce_actual','scopes','details','created_at','finalized_at'] THEN
   RAISE EXCEPTION 'Incompatible PoolAdapt executions schema';
 END IF;
 IF (SELECT array_agg(version) FROM pooladapt.schema_version) <> ARRAY[1] THEN
   RAISE EXCEPTION 'Incompatible PoolAdapt version';
 END IF;
END $$;
GRANT CONNECT ON DATABASE neondb TO pooladapt_app;
GRANT USAGE ON SCHEMA pooladapt TO pooladapt_app;
GRANT SELECT ON pooladapt.schema_version TO pooladapt_app;
GRANT SELECT, INSERT, UPDATE ON pooladapt.runtime_state, pooladapt.allowance,
  pooladapt.dispatch, pooladapt.executions TO pooladapt_app;
GRANT USAGE, SELECT ON SEQUENCE pooladapt.executions_sequence_seq TO pooladapt_app;
REVOKE CREATE ON SCHEMA pooladapt FROM pooladapt_app;
COMMIT;

-- Verification (as pooladapt_app or owner):
-- SELECT current_database(), current_user, version,
-- has_schema_privilege('pooladapt_app','pooladapt','CREATE') AS runtime_can_ddl
-- FROM pooladapt.schema_version;
