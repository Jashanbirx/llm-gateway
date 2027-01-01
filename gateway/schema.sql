CREATE TABLE IF NOT EXISTS teams (
  id              serial PRIMARY KEY,
  name            text UNIQUE NOT NULL,
  monthly_budget  numeric(12,4) NOT NULL,
  mask_pii        boolean NOT NULL DEFAULT true,
  injection       text NOT NULL DEFAULT 'block' CHECK (injection IN ('block','flag','off')),
  output_guard    boolean NOT NULL DEFAULT false,
  blocked_terms   text[] NOT NULL DEFAULT '{}',
  created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS api_keys (
  id          serial PRIMARY KEY,
  team_id     int NOT NULL REFERENCES teams(id),
  name        text NOT NULL,
  key_hash    text UNIQUE NOT NULL,   -- sha256; the key itself is shown once and never stored
  key_prefix  text NOT NULL,
  rpm         int NOT NULL CHECK (rpm > 0),
  revoked_at  timestamptz,
  created_at  timestamptz NOT NULL DEFAULT now()
);

-- One row per request. Prompt and reply text are never stored.
CREATE TABLE IF NOT EXISTS usage_logs (
  ts                 timestamptz NOT NULL,
  request_id         text NOT NULL,
  team_id            int NOT NULL,
  key_id             int NOT NULL,
  requested_model    text NOT NULL,
  provider           text,
  model              text,
  tier               text,
  status             int NOT NULL,
  error_code         text,
  cache              text NOT NULL,   -- off | miss | exact | semantic
  stream             boolean NOT NULL,
  prompt_tokens      int NOT NULL,
  completion_tokens  int NOT NULL,
  cost_usd           double precision NOT NULL,
  baseline_usd       double precision NOT NULL,  -- same tokens on the strong model, no cache
  latency_ms         double precision NOT NULL,
  ttft_ms            double precision,
  overhead_ms        double precision NOT NULL,  -- latency minus time waiting on providers
  attempts           int NOT NULL,
  hedged             boolean NOT NULL,
  pii_masked         int NOT NULL,
  injection          boolean NOT NULL,
  prompt_name        text,
  prompt_version     int
);
CREATE INDEX IF NOT EXISTS usage_logs_ts ON usage_logs (ts);
CREATE INDEX IF NOT EXISTS usage_logs_team_ts ON usage_logs (team_id, ts);

CREATE TABLE IF NOT EXISTS audit_log (
  id       bigserial PRIMARY KEY,
  ts       timestamptz NOT NULL DEFAULT now(),
  actor    text NOT NULL,
  action   text NOT NULL,
  detail   jsonb NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
  id         bigserial PRIMARY KEY,
  ts         timestamptz NOT NULL DEFAULT now(),
  team_id    int NOT NULL REFERENCES teams(id),
  month      text NOT NULL,
  threshold  int NOT NULL,
  spent      double precision NOT NULL,
  UNIQUE (team_id, month, threshold)
);

-- Versions of a prompt with weight > 0 share its traffic in proportion to weight (A/B test).
CREATE TABLE IF NOT EXISTS prompts (
  name        text NOT NULL,
  version     int NOT NULL,
  template    text NOT NULL,
  model       text,
  weight      int NOT NULL DEFAULT 100 CHECK (weight >= 0),
  created_at  timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (name, version)
);
