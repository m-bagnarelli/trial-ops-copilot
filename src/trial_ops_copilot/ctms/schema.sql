-- Simulated CTMS (Clinical Trial Management System).
-- Written ONLY by the MCP action server (and by the seed script). Read by the KG loader.

CREATE TABLE IF NOT EXISTS studies (
    nct_id      TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    phase       TEXT
);

CREATE TABLE IF NOT EXISTS sites (
    site_code   TEXT PRIMARY KEY,            -- "0042"
    site_key    TEXT NOT NULL UNIQUE,        -- stable hash from the public snapshot
    nct_id      TEXT NOT NULL REFERENCES studies(nct_id),
    facility    TEXT NOT NULL,
    city        TEXT,
    country     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cras (
    cra_id      TEXT PRIMARY KEY,            -- "CRA-01"
    name        TEXT NOT NULL,               -- fictional
    email       TEXT NOT NULL,               -- fictional, @example.com
    country     TEXT NOT NULL,
    active      INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS site_assignments (
    site_code   TEXT NOT NULL REFERENCES sites(site_code),
    cra_id      TEXT NOT NULL REFERENCES cras(cra_id),
    role        TEXT NOT NULL CHECK (role IN ('primary', 'backup')),
    assigned_on TEXT NOT NULL,               -- ISO date
    PRIMARY KEY (site_code, role)
);

CREATE TABLE IF NOT EXISTS monitoring_visits (
    visit_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    site_code   TEXT NOT NULL REFERENCES sites(site_code),
    cra_id      TEXT NOT NULL REFERENCES cras(cra_id),
    visit_date  TEXT NOT NULL,               -- ISO date
    visit_type  TEXT NOT NULL CHECK (visit_type IN ('SIV', 'IMV', 'COV')),
    status      TEXT NOT NULL CHECK (status IN ('scheduled', 'completed', 'cancelled')),
    notes       TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS protocol_deviations (
    deviation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    site_code    TEXT NOT NULL REFERENCES sites(site_code),
    reported_on  TEXT NOT NULL,              -- ISO date
    description  TEXT NOT NULL,
    severity     TEXT NOT NULL CHECK (severity IN ('minor', 'major', 'critical')),
    status       TEXT NOT NULL CHECK (status IN ('open', 'closed')) DEFAULT 'open',
    reported_by  TEXT REFERENCES cras(cra_id),
    created_at   TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_visits_site ON monitoring_visits(site_code, visit_date);
CREATE INDEX IF NOT EXISTS idx_deviations_site ON protocol_deviations(site_code);
