-- Mark teams created through the public eval hook so a global daily INR cap
-- can be enforced across eval teams without affecting normal teams.
ALTER TABLE teams
    ADD COLUMN IF NOT EXISTS is_eval BOOLEAN NOT NULL DEFAULT false;
